# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "sounddevice"]
# ///
"""MRT3 thin client: sends live audio to the MRT3 server and plays its accompaniment in time.

  uv run http://SERVER:8765/mrt3_client.py --server SERVER

The server address is remembered, and can also be typed on the page. Opens a control page in your browser. Audio goes through whichever devices you pick there.
"""
import argparse, collections, gc, http.server, json, os, pathlib, queue, secrets, signal, socket, struct, sys, threading, time, urllib.request, webbrowser
import numpy as np

SR, FRAME, PART, PARTS, LEAD = 48000, 1920, 320, 6, 6
HDR = struct.Struct("<2sBBII")
RING = 200                        # frames (8 s) of accompaniment and dry input kept
FADE = 64                         # samples (1.3 ms) of fade around every gap or jump
SAVE = pathlib.Path.home() / ".mrt3_client.json"
RUNNING = pathlib.Path.home() / ".mrt3_client.url"      # address of the client that is already open, if any
DEFAULTS = {"prompt": "funk bass", "role": "bass", "style": 1.4, "audio": .6, "rolecfg": 3.6, "temp": 1.0, "topk": 30,
            "ingain": 0.0, "outgain": 0.0, "through": False, "echo": False, "nudge": 0.0, "input": "", "output": "", "server": "", "reset": 0}
LIMITS = {"style": (-1, 4), "audio": (0, 2), "rolecfg": (-1, 4), "temp": (.1, 2), "topk": (1, 1024),
          "ingain": (-40, 40), "outgain": (-60, 12), "nudge": (-150, 150)}
THROUGH_DELAY = (.03, .15)        # s; hearing the input too delays everything by this much, growing if buffers are large

db = lambda x: 20 * np.log10(max(float(x), 1e-5))


class Voice:
    """Reads a ring buffer at a moving position, fading around missing samples and jumps so neither clicks."""

    def __init__(self, ready):
        self.buf = np.zeros((RING * FRAME, 2), "f4"); self.ready = ready; self.at = None; self.env = 0.0

    def play(self, at, rate, n):
        out = np.zeros((n, 2), "f4")
        if self.at is not None and abs(at - self.at) > 1 and self.env > 0:        # jump: fade the old position out
            m = min(n, FADE); out[:m] = self._read(self.at + np.arange(m)) * (self.env * np.linspace(1, 0, m))[:, None]; self.env = 0.0
        pos = at + rate * np.arange(n); i = np.floor(pos).astype(np.int64); lo = int(i[0]) - FADE; self.at = at + rate * n
        ok = self.ready(lo, int(i[-1]) + FADE + 3)
        if self.env >= 1 and ok.all(): return out + self._read(pos)
        if self.env <= 0 and not ok.any(): return out
        c = np.concatenate([[0], np.cumsum(ok)]); j = i - lo + 1
        env = np.minimum(np.minimum(c[j] - c[j - FADE], c[j + FADE] - c[j]), self.env * FADE + np.arange(1, n + 1)) / FADE
        self.env = float(env[-1])
        return out + self._read(pos) * env[:, None]

    def _read(self, pos):                                         # 4-point Hermite interpolation
        i = np.floor(pos).astype(np.int64); t = (pos - i)[:, None].astype("f4"); L = len(self.buf)
        a, b, c, d = (self.buf[(i + k) % L] for k in (-1, 0, 1, 2))
        return b + .5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)))


class Echo:
    """Removes what this client is playing from a microphone's signal: a partitioned frequency-domain Kalman filter.

    It learns the path from speaker to microphone while both sides play, and adds no delay. The reference is
    kept at input sample positions, so differing device clocks are already accounted for.
    """
    TAPS, EARLY, KEEP = 36, 240, .9995                            # 240 ms of path, from 5 ms before the reported time

    def __init__(self):
        self.ref = np.zeros((2 * SR, 2), "f4"); self.end = None; self.tail = np.zeros((3, 2), "f4"); self.reset()

    def reset(self):
        B = PART + 1; self.X = np.zeros((self.TAPS, 2, B), "c8"); self.W = np.zeros((2, self.TAPS, 2, B), "c8")
        self.P = np.full((2, self.TAPS, 2, B), .2, "f4") * (.05 + np.exp(-np.arange(self.TAPS) / 4, dtype="f4"))[:, None, None]; self.N = None; self.turn = 0

    def played(self, at, rate, y):
        """y is being heard from input position at, advancing by rate per sample."""
        n = len(y); y = np.concatenate([self.tail, y]); self.tail = y[-3:].copy(); end = int(np.floor(at + rate * (n - 2))); L = len(self.ref)
        if self.end is None or not 0 <= at - self.end < SR // 2: self.end = int(np.ceil(at)) if self.end is None or at < self.end - 8 else self.end
        if at - self.end > 8: k = np.arange(max(self.end, int(at) - L), int(at)); self.ref[k % L] = 0; self.end = int(at)
        k = np.arange(self.end, end + 1)
        if not len(k): return
        q = np.clip((k - at) / rate + 3, 1, n + .999); i = np.floor(q).astype(np.int64); t = (q - i)[:, None].astype("f4")
        a, b, c, d = y[i - 1], y[i], y[np.minimum(i + 1, n + 2)], y[np.minimum(i + 2, n + 2)]
        self.ref[k % L] = b + .5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a))); self.end = end + 1

    def cancel(self, x, at):
        """x: one part of input, whose first sample is number at."""
        k = np.arange(at - PART, at + PART) + self.EARLY; r = self.ref[k % len(self.ref)] * ((k >= 0) & (k < (self.end or 0)))[:, None]
        self.X = np.roll(self.X, 1, 0); self.X[0] = np.fft.rfft(np.stack([r[:, 0] + r[:, 1], r[:, 0] - r[:, 1]]) / 2)     # middle and side
        X = self.X; same = np.array_equal(x[:, 0], x[:, 1]); m = 1 if same else 2; W, P = self.W[:m], self.P[:m]
        e = x[:, :m].T - np.fft.irfft((W * X).sum((1, 2)))[:, PART:]
        E = np.fft.rfft(np.concatenate([np.zeros_like(e), e], 1)).astype("c8"); pe = np.abs(E) ** 2
        self.N = pe if self.N is None or len(self.N) != m else self.N + .1 * (pe - self.N)
        XX = np.abs(X) ** 2; g = P / ((XX * P).sum((1, 2)) + 2 * self.N + 1e-6)[:, None, None]
        W += g * X.conj() * E[:, None, None]; P *= 1 - .5 * g * XX; P += (1 - self.KEEP) * np.abs(W) ** 2
        j = slice(self.turn, None, 6); self.turn = (self.turn + 1) % 6                       # keep each piece causal, a sixth at a time
        w = np.fft.irfft(W[:, j]); w[..., PART:] = 0; W[:, j] = np.fft.rfft(w)
        if not np.isfinite(e).all(): self.reset(); return x
        return np.repeat(e.T, 2, 1).astype("f4") if same else e.T.astype("f4")


class Session:
    """Everything that belongs to one run of audio. Replaced whole, so no thread ever sees half of a new one."""

    def __init__(self, settings, send):
        self.s, self.send = settings, send; self.sid = secrets.randbits(32); self.n = 0
        self.offset = self.rp = self.lastg = None; self.odd = self.breaks = self.jumps = self.late = 0
        self.pending = np.zeros((0, 2), "f4"); self.have = np.zeros((RING, PARTS), bool); self.tag = np.full(RING, -1)
        self.wet = Voice(self._wet_ready); self.dry = Voice(lambda lo, hi: (np.arange(lo, hi) >= 0) & (np.arange(lo, hi) < self.n))
        self.back = THROUGH_DELAY[0]; self.lastt = 0.0; self.echo = Echo(); self.echoing = False; self.slack = collections.deque(maxlen=250); self.inpk = self.outpk = 0.0

    def _wet_ready(self, lo, hi):
        p = np.arange(lo // PART, (hi - 1) // PART + 1); f = p // PARTS
        ok = (self.tag[f % RING] == f) & self.have[f % RING, p % PARTS]
        return np.repeat(ok, PART)[lo - int(p[0]) * PART:][:hi - lo]

    def on_input(self, x, adc):
        if not len(x): return
        x = np.nan_to_num(np.repeat(x, 2, 1) if x.shape[1] == 1 else x[:, :2])
        seen = adc - self.n / SR
        if self.offset is None: self.offset = seen
        elif abs(seen - self.offset) > .02:                       # dropped input or a device hiccup
            self.odd += 1
            if self.odd >= 5: self.offset = seen; self.odd = 0; self.breaks += 1; self.back = THROUGH_DELAY[0]
        else: self.odd = 0; self.offset += min(.2, len(x) / SR) * (seen - self.offset)      # 1 s average
        self.dry.buf[(self.n + np.arange(len(x))) % len(self.dry.buf)] = x; self.n += len(x)
        self.pending = np.concatenate([self.pending, x])
        while len(self.pending) >= PART:                          # each 6.7 ms part leaves as soon as it exists
            i = (self.n - len(self.pending)) // PART
            x = self.pending[:PART]; self.pending = self.pending[PART:]
            if self.s["echo"]:
                if not self.echoing: self.echo.reset()
                x = self.echo.cancel(x, i * PART)
            self.echoing = bool(self.s["echo"]); x = np.clip(x * 10 ** (self.s["ingain"] / 20), -1, 1)
            self.inpk = max(self.inpk * np.exp(-PART / SR / .2), float(np.abs(x).max())); pcm = (x * 32767).astype("<i2").tobytes()
            self.send(HDR.pack(b"M3", 1, i % PARTS, self.sid, i // PARTS) + pcm)

    def on_output(self, n, dac):
        if self.offset is None or not n: return np.zeros((n, 2), "f4")
        want = (dac - self.offset) * SR
        if self.rp is None or abs(want - self.rp) > 1200:         # start, or a device jumped by over 25 ms
            self.jumps += self.rp is not None; self.rp = want
        rate = 1 + float(np.clip((want - self.rp) / SR, -.002, .002))   # absorbs clock drift, inaudibly
        at = self.rp; self.rp += rate * n; t0, t1 = self.lastt, float(self.s["through"]); self.lastt = t1
        if t1:                                                    # is the input we are about to play here yet?
            short = self.rp + FADE + 4 - self.back * SR - self.n
            if short > 0: self.back = min(THROUGH_DELAY[1], self.back + short / SR + .005)
        gain = 10 ** (self.s["outgain"] / 20); g0 = gain if self.lastg is None else self.lastg; self.lastg = gain
        out = self.wet.play(at + self.shift(), rate, n) * np.linspace(g0, gain, n)[:, None]
        if t0 or t1: out = out + self.dry.play(at - self.back * SR, rate, n) * np.linspace(t0, t1, n)[:, None]
        else: self.dry.at = None; self.dry.env = 0.0
        self.outpk = max(self.outpk * np.exp(-n / SR / .2), float(np.abs(out).max()))
        out = np.clip(out, -1, 1).astype("f4"); self.echo.played(at, rate, out)
        return out

    def shift(self): return -self.s["nudge"] / 1000 * SR - (self.back * SR if self.s["through"] else 0)

    def on_reply(self, k, part, body):
        f = k + LEAD; r = f % RING
        if self.tag[r] != f: self.have[r] = False; self.tag[r] = f
        at = r * FRAME + part * PART
        self.wet.buf[at:at + PART] = np.frombuffer(body, "<i2").reshape(-1, 2).astype("f4") / 32768
        self.have[r, part] = True; rp = self.rp
        if rp is not None and part == PARTS - 1:                  # time left before this frame is needed
            left = (f * FRAME - rp - self.shift()) / SR * 1e3; self.slack.append(left); self.late += left < 0


class Engine:
    """Aligns three clocks: input device, output device, and the server's 40 ms frames.

    Input sample n is heard at time n / SR + offset. The server's reply to frame k belongs at
    input sample (k + LEAD) * FRAME, so the output reads whichever sample is due when the DAC plays it.
    """

    def __init__(self, host, port, settings):
        self.s = settings; self.connect(host, port)
        # Not connect()ed: a connected socket stays tied to the network the Mac was on when it was made.
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); self.sock.bind(("", 0))
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        self.outbox = queue.SimpleQueue(); self.rtt = None; self.extra = {}
        self.start_session()
        for f in (self._send, self._receive, self._control): threading.Thread(target=f, daemon=True).start()

    def connect(self, host, port): self.host, self.port, self.addr = host, port, None; self.server = {}; self.heard = -1e9

    def start_session(self): self.q = Session(self.s, self.outbox.put)

    def on_input(self, x, adc):
        """x: float32 (n, 1 or 2) whose first sample reached the input at time adc."""
        self.q.on_input(x, adc)

    def on_output(self, n, dac):
        """Returns float32 (n, 2) to be heard from time dac."""
        return self.q.on_output(n, dac)

    def _send(self):
        while True:
            p = self.outbox.get()
            try: self.addr and self.sock.sendto(p, self.addr)
            except OSError: pass

    def _control(self):
        while True:
            to = self.host, self.port
            try:
                if to[0] and not self.addr: at = socket.gethostbyname(to[0]), to[1]; self.addr = at if to == (self.host, self.port) else None
            except (OSError, UnicodeError): pass                                  # no network yet; keep trying
            c = {k: self.s[k] for k in ("prompt", "role", "style", "audio", "rolecfg", "temp", "topk", "reset")}
            c.update(self.extra, t=time.monotonic())
            self.outbox.put(HDR.pack(b"M3", 3, 0, self.q.sid, 0) + json.dumps(c).encode()); time.sleep(.5)

    def _receive(self):
        while True:
            try: data, addr = self.sock.recvfrom(4096)
            except OSError: time.sleep(.01); continue
            if len(data) < HDR.size or addr != self.addr: continue
            magic, kind, part, sid, k = HDR.unpack_from(data); body = data[HDR.size:]; q = self.q
            if magic != b"M3" or sid != q.sid: continue
            if kind == 4:
                try: self.server = json.loads(body); self.heard = time.monotonic(); self.rtt = (self.heard - self.server["t"]) * 1e3
                except (ValueError, TypeError, KeyError): pass
            elif kind == 2 and part < PARTS and len(body) == PART * 4: q.on_reply(k, part, body)

    def stats(self):
        q = self.q; sl = list(q.slack); sv = self.server; up = time.monotonic() - self.heard < 2.5
        return {"server": self.host, "connected": up, "ready": up and bool(sv.get("ready")), "busy": bool(sv.get("busy")), "rtt": self.rtt and round(self.rtt, 1),
                "applied": sv.get("prompt"), "gpu50": sv.get("ms50"), "gpu99": sv.get("ms99"), "lost": sv.get("lost"), "skipped": sv.get("skipped"),
                "spare": round(float(np.median(sl))) if sl else None, "sparemin": round(min(sl)) if sl else None,
                "late": int(q.late), "jumps": int(q.jumps), "in": round(db(q.inpk), 1), "out": round(db(q.outpk), 1), "back": round(q.back * 1e3)}


class Devices:
    """Owns the two PortAudio streams. Input and output may be entirely different devices.

    On macOS both streams' timestamps come from the same host clock, so they can be compared. PortAudio converts to
    48 kHz itself and leaves a device's own rate alone unless told otherwise, so other apps are not disturbed.
    """

    def __init__(self, engine):
        import sounddevice as sd
        self.sd, self.e, self.streams, self.error, self.lock = sd, engine, [], "", threading.Lock()
        self.on = self.loop = False; self.beat = [0.0, 0.0]; self.names = ["", ""]
        threading.Thread(target=self._watch, daemon=True).start()

    def _refresh(self):                                           # PortAudio only looks for devices when it starts up
        try: self.sd._terminate()
        except Exception: pass
        self.sd._initialize()

    def _named(self, kind):
        """(label, info) for each device; a second device with the same name becomes 'name (2)'."""
        seen = collections.Counter(); out = []
        for i, d in enumerate(self.sd.query_devices()):
            if d[f"max_{kind}_channels"]:
                seen[d["name"]] += 1; k = seen[d["name"]]; out.append((d["name"] + (f" ({k})" if k > 1 else ""), {**d, "index": i}))
        return out

    def _default(self, kind):
        try: i = self.sd.query_devices(kind=kind)["index"]        # raises if there is none (index -1)
        except Exception: return None
        return next((x for x in self._named(kind) if x[1]["index"] == i), None)

    def _find(self, name, kind):
        x = next((x for x in self._named(kind) if x[0] == name), None) if name else self._default(kind)
        if x: return x
        raise RuntimeError(f"The {kind} \u201c{name}\u201d is not connected." if name else f"This computer has no default {kind}. Choose one below.")

    def list(self, rescan=False):
        with self.lock:
            if rescan and not self.streams: self._refresh()
            out = {k + "s": [x[0] for x in self._named(k)] for k in ("input", "output")}
            return {**out, **{k: (self._default(k) or [""])[0] for k in ("input", "output")}}

    def start(self):
        with self.lock: self._start()

    def _start(self):
        self._close(); e = self.e; e.start_session(); self.error = ""; beat = self.beat; beat[:] = [time.monotonic() + 8] * 2
        def cin(x, n, t, status): beat[0] = time.monotonic(); e.on_input(x, t.inputBufferAdcTime or t.currentTime)
        def cout(x, n, t, status):
            beat[1] = time.monotonic(); y = e.on_output(n, t.outputBufferDacTime or t.currentTime)
            x[:] = y if x.shape[1] == 2 else y.mean(1, keepdims=True)
        what = "sound devices"
        try:
            self._refresh(); found = [self._find(e.s[k], k) for k in ("input", "output")]; self.names = [x[0] for x in found]
            self.loop = self.names[0] == self.names[1] and any(w in self.names[0].lower() for w in ("blackhole", "loopback", "soundflower", "vb-cable"))
            for kind, make, cb, (what, d) in zip(("input", "output"), (self.sd.InputStream, self.sd.OutputStream), (cin, cout), found):
                # "low" means 64-sample buffers on a Mac, 750 Python callbacks a second; 4 ms more makes them about 256.
                self.streams.append(make(device=d["index"], channels=min(2, d[f"max_{kind}_channels"]), samplerate=SR, dtype="float32",
                                         latency=d[f"default_low_{kind}_latency"] + .004, callback=cb))
            for s, what in zip(self.streams, self.names): s.start()
            self.on = True
        except RuntimeError as x: self.error = str(x); self._close()
        except Exception as x: self.error = f"Could not open {what}: {x}"; self._close()

    def _close(self):
        self.on = False
        for s in self.streams:
            try: s.close()
            except Exception: pass
        self.streams = []

    def stop(self):
        with self.lock: self._close(); self.error = ""

    def running(self): return self.on

    def _watch(self):
        """PortAudio still calls a stream active after its device is unplugged, so watch for callbacks drying up."""
        breaks = 0
        while True:
            time.sleep(1)
            with self.lock:
                q = self.e.q; new = q.breaks - breaks; breaks = q.breaks
                if not self.on: continue
                dead = [n for n, b in zip(self.names, self.beat) if time.monotonic() - b > 2]
                if dead: self._close(); self.error = f"{dead[0]} stopped sending or taking audio. If it was unplugged, reconnect it and press Start."
                elif new >= 3: self._start()                      # another app changed the device's sample rate


PAGE = r"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width"><title>MRT3</title><style>
:root{color-scheme:light dark;--bg:#f6f5f2;--fg:#1d1d1b;--mut:#6d6b66;--line:#d9d6cf;--acc:#b4491f;--on:#fff}
@media(prefers-color-scheme:dark){:root{--bg:#191a1b;--fg:#ecebe8;--mut:#9b9993;--line:#36373a;--acc:#ef8354;--on:#191a1b}}
*{box-sizing:border-box}body{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui;max-width:640px;margin:0 auto;padding:24px 20px}
h1{font-size:19px;margin:0}header{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
section{border-top:1px solid var(--line);margin-top:18px;padding-top:14px}label{display:grid;grid-template-columns:130px minmax(0,1fr) 44px;gap:12px;align-items:center;margin:9px 0}
select,input[type=text]{font:inherit;width:100%;padding:7px;border:1px solid var(--line);border-radius:6px;background:transparent;color:inherit;grid-column:2/4}
option{color:#111;background:#fff}:focus-visible{outline:2px solid var(--acc);outline-offset:2px}input[type=range]{width:100%;accent-color:var(--acc)}input[type=checkbox]{width:18px;height:18px;accent-color:var(--acc)}
output{text-align:right;font-variant-numeric:tabular-nums}button{font:inherit;padding:8px 16px;border-radius:6px;border:1px solid var(--line);background:transparent;color:inherit;cursor:pointer}
button:disabled{opacity:.5;cursor:default}button.go{background:var(--acc);border-color:var(--acc);color:var(--on)}.bar{grid-column:2/4;height:10px;border-radius:5px;background:var(--line);overflow:hidden}.bar i{display:block;height:100%;background:var(--mut);transform:scaleX(0);transform-origin:left}.bar i.hot{background:var(--acc)}small,.mut{color:var(--mut)}#err{color:var(--acc);font-weight:600}summary{cursor:pointer}
label{position:relative}.tip{display:none;position:absolute;left:0;right:0;top:calc(100% + 4px);z-index:9;padding:8px 11px;border-radius:6px;background:var(--fg);color:var(--bg);font-size:13px;pointer-events:none}
label:hover>.tip,label:has(:focus-visible:not([type=text]))>.tip{display:block;animation:tip .35s step-end}@keyframes tip{from{opacity:0}}</style>
<header><div><h1>MRT3 accompaniment</h1><span class=mut id=state>Connecting…</span></div><div><button id=quit>Quit</button> <button id=new title="Makes the model forget what it has heard and played so far. Use it after changing the style.">Forget</button> <button id=go class=go>Start</button></div></header>
<p id=err role=alert></p>
<section><label>Server<input type=text id=server maxlength=200 placeholder="Address of your server" autocapitalize=off autocorrect=off spellcheck=false></label>
<label>Listen to<select id=input></select></label><label>Play through<select id=output></select></label>
<label>Input level<div class=bar id=min role=meter aria-label="Input level" aria-valuemin=-60 aria-valuemax=0><i></i></div></label><label>Output level<div class=bar id=mout role=meter aria-label="Output level" aria-valuemin=-60 aria-valuemax=0><i></i></div></label>
<label>Hear input too<input type=checkbox id=through></label><label>Ignore speakers<input type=checkbox id=echo></label><button id=scan>Look for new devices</button></section>
<section><label>Style<input type=text id=prompt maxlength=200></label><label>Play as<select id=role></select></label>
<label>Input gain, dB<input type=range id=ingain min=-20 max=30 step=1><output></output></label>
<label>Output gain, dB<input type=range id=outgain min=-40 max=12 step=1><output></output></label>
<label>Nudge, ms<input type=range id=nudge min=-150 max=150 step=1><output></output></label><small>Left plays earlier, right plays later.</small></section>
<section><details><summary>Model settings</summary>
<label>Follow style<input type=range id=style min=-1 max=4 step=.2><output></output></label><label>Follow playing<input type=range id=audio min=0 max=2 step=.1><output></output></label>
<label>Follow role<input type=range id=rolecfg min=-1 max=4 step=.2><output></output></label><label>Randomness<input type=range id=temp min=.1 max=2 step=.1><output></output></label>
<label>Variety<input type=range id=topk min=1 max=200 step=1><output></output></label></details></section>
<section><small id=stats></small></section>
<script>
const T="__TOKEN__",$=i=>document.getElementById(i),keys=["prompt","role","ingain","outgain","nudge","style","audio","rolecfg","temp","topk","through","echo","input","output","server"];
const api=(p,b)=>fetch(p,{method:b?"POST":"GET",headers:{"X-Token":T},body:b?JSON.stringify(b):null}).then(r=>{if(r.status==403)location.reload();return r.json()});
let style="",loudest=-99,running=false,timers={},wasUp=true;
const roles=[["bass","Bass"],["drums","Drums"],["other","Other instruments"],["bass+drums","Bass and drums"],["bass+other","Bass and others"],["drums+other","Drums and others"],["bass+drums+other","Full band"],["","Let it choose"]];
$("role").append(...roles.map(([v,t])=>new Option(t,v)));
function fill(id,names,def,cur){const s=$(id);s.replaceChildren(new Option("System default ("+(def||"none")+")",""),...names.map(n=>new Option(n,n)));if(cur&&!names.includes(cur))s.append(new Option(cur+" (missing)",cur));s.value=cur}
function show(k){const e=$(k),o=e.nextElementSibling;if(o&&o.tagName=="OUTPUT")o.textContent=e.value}
async function load(rescan){const d=await api("/devices"+(rescan?"?rescan":"")),s=await api("/settings");fill("input",d.inputs,d.input,s.input);fill("output",d.outputs,d.output,s.output);
 for(const k of keys){if(k=="input"||k=="output")continue;const e=$(k);if(e.type=="checkbox")e.checked=s[k];else e.value=s[k]??"";show(k)}style=s.prompt}
$("prompt").addEventListener("blur",e=>{if(!e.target.value.trim())e.target.value=style});
for(const k of keys)$(k).addEventListener("input",()=>{show(k);clearTimeout(timers[k]);const e=$(k);if(k=="prompt"){if(!e.value.trim())return;style=e.value}
 timers[k]=setTimeout(()=>api("/settings",{[k]:e.type=="checkbox"?e.checked:e.type=="range"?+e.value:e.value}),e.type=="text"?700:0)});
$("go").onclick=async()=>{$("go").disabled=true;try{await api(running?"/stop":"/start",{})}catch{}$("go").disabled=false};$("quit").onclick=()=>api("/quit",{});$("new").onclick=()=>api("/reset",{});$("scan").onclick=()=>load(true);
// Rewriting a button's text between press and release makes Safari drop the click, so only touch what changed.
const tips={"server":"The address of the Linux machine running the model.","input":"The sound the model hears and plays along with. For Ableton or Logic, choose BlackHole.","output":"Where you hear the model. Don't choose the device it listens to, or it will hear itself.","echo":"For a microphone in the same room as the speakers: takes the model's own sound back out of the mic, so it hears only you. Needs about 10 seconds to learn the room. Leave it off with headphones or BlackHole.","through":"Also plays what the model hears, in time with it. Turn it on if your DAW only plays into BlackHole. Leave it off with a microphone.","prompt":"The sound or genre you want, in words. Naming instruments helps: \"upright bass and brushed drums\" says more than \"jazz\".","role":"Which part the model should play. If it plays something else, name the instruments in Style or raise Follow role.","ingain":"How loud your playing is to the model. Raise it if the input level barely moves.","outgain":"How loud the model is. This doesn't change what it plays.","nudge":"Lines the model up with you by ear. If it drags, move left. If it rushes, move right.","style":"How strongly it sticks to your Style text. Higher follows the words more closely, lower lets it wander. Normal: 1.4","audio":"How strongly it reacts to what you play. Higher follows you more closely, lower makes it more independent. Normal: 0.6","rolecfg":"How strongly it sticks to the part in Play as. Raise it if other instruments creep in. Normal: 3.6","temp":"How adventurous it is. Low is safe and repetitive, high is surprising and can get messy. Normal: 1","topk":"How many options it considers for each tiny slice of sound. Low is more predictable, high is more varied. Normal: 30"};
for(const k in tips){const t=document.createElement("span");t.className="tip";t.id="tip-"+k;t.setAttribute("role","tooltip");t.textContent=tips[k];$(k).setAttribute("aria-describedby",t.id);$(k).closest("label").append(t)}
function put(id,v){const e=$(id);if(e.textContent!==v)e.textContent=v}
function bar(id,db){const e=$(id),v=Math.max(-60,Math.min(0,db)),i=e.firstElementChild;e.dataset.db=v;e.setAttribute("aria-valuenow",Math.round(v));i.style.transform=`scaleX(${(v+60)/60})`;i.className=v>-3?"hot":""}
let lag=0;
function levels(s){loudest=running?Math.max(loudest-.1,s.in):-99;bar("min",running?s.in:-60);bar("mout",running?s.out:-60);lag=Math.max(lag*.9,Date.now()-s.now)}
function update(s){running=s.running;put("go",running?"Stop":"Start");$("scan").disabled=running;if(!wasUp)$("go").disabled=false;wasUp=true;
 put("state",!s.server?"Type the server's address below":!s.connected?"No answer from the server":s.busy?"The server is busy with another session":!s.ready?"The model is loading…":running?"Playing":"Ready");
 put("err",s.error||(!running?"":s.loop?"Listening to and playing through the same virtual device: the model will hear itself. Choose another output.":s.connected&&s.sparemin!==null&&s.sparemin<0?"Some of the accompaniment is arriving too late to play. Use a network cable, and avoid Bluetooth outputs.":s.in<=-90?"Nothing is coming in. If something should be, check Listen to, and Microphone under Privacy & Security in System Settings.":loudest<-24?"Your input is very quiet, so the model can barely follow you. Raise Input gain until the input bar is about three quarters full.":""));
 put("stats",`Time to spare: ${s.spare??"–"} ms, worst ${s.sparemin??"–"} · Network: ${s.rtt??"–"} ms · Model: ${s.gpu50??"–"} ms of each 40 (slowest ${s.gpu99??"–"}) · Late: ${s.late} · Lost: ${s.lost??0} · Skips: ${s.jumps} · Page: ${Math.round(lag)} ms behind`+($("through").checked?` · Everything is delayed ${s.back} ms so you hear both together`:""));}
// The client pushes levels 20 times a second and the rest 5 times. Timers in the page would be slowed down by the browser.
async function listen(){try{update(await api("/stats"))}catch{return gone()}
 const es=new EventSource("/events?"+T);es.onmessage=e=>{const s=JSON.parse(e.data);if("running" in s)update(s);levels(s)};es.onerror=()=>{es.close();gone()}}
function gone(){put("state","The client has quit. Open it again to carry on.");put("err","");$("go").disabled=true;wasUp=false;setTimeout(listen,2000)}
load();listen();</script>"""


def clean(new):
    out = {}
    for k, v in new.items():
        if k in LIMITS and isinstance(v, (int, float)) and v == v: lo, hi = LIMITS[k]; out[k] = min(hi, max(lo, v))
        elif k == "prompt" and isinstance(v, str): out.update({k: v.strip()[:200]} if v.strip() else {})     # never blank
        elif k in ("role", "input", "output", "server") and isinstance(v, str): out[k] = v[:200]
        elif k in ("through", "echo"): out[k] = bool(v)
    return out


def save(s):
    try: tmp = SAVE.with_suffix(".tmp"); tmp.write_text(json.dumps({k: v for k, v in s.items() if k != "reset"})); os.replace(tmp, SAVE)
    except OSError: pass


def address(server, port=8765):
    """'host' or 'host:port' as (host, port)."""
    host, _, p = server.strip().partition(":"); return host, int(p) if p.isdigit() and 0 < int(p) < 65536 else port


def ui(engine, devices, port, browser):
    token = secrets.token_urlsafe(16); s = engine.s; saving = threading.Lock()

    def status(): return {**engine.stats(), "running": devices.running(), "error": devices.error, "loop": devices.loop}
    def levels(): return {"in": round(db(engine.q.inpk), 1), "out": round(db(engine.q.outpk), 1), "now": round(time.time() * 1000)}

    class H(http.server.BaseHTTPRequestHandler):
        def reply(self, body, kind="application/json"):
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(200); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)
        def allowed(self):                                        # other web pages must not be able to open the mic
            if self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost") and (self.path in ("/", "/ping") or self.path == "/events?" + token or self.headers.get("X-Token") == token): return True
            self.send_error(403); return False
        def do_GET(self):
            if not self.allowed(): return
            if self.path == "/": self.reply(PAGE.replace("__TOKEN__", token).encode(), "text/html; charset=utf-8")
            elif self.path == "/ping": self.reply(b"mrt3-client", "text/plain")
            elif self.path == "/settings": self.reply(s)
            elif self.path.startswith("/devices"): self.reply(devices.list("rescan" in self.path))
            elif self.path == "/stats": self.reply(status())
            elif self.path.startswith("/events"): self.stream()
            else: self.send_error(404)
        def stream(self):
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-store"); self.end_headers(); n = 0
            try:
                while True:
                    d = levels() if n % 4 else {**status(), **levels()}; n += 1
                    self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\n"); time.sleep(.05)
            except OSError: pass                                      # the page was closed
        def do_POST(self):
            if not self.allowed(): return
            try: body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 10000)) or b"{}"); new = clean(body)
            except (ValueError, AttributeError): return self.send_error(400)
            if self.path == "/settings":
                s.update(new)
                if "server" in new: engine.connect(*address(new["server"]))
                with saving: save(s)
                if {"input", "output"} & set(new) and devices.running(): devices.start()
            elif self.path == "/start": devices.start()
            elif self.path == "/stop": devices.stop()
            elif self.path == "/reset": s["reset"] += 1
            elif self.path == "/quit": threading.Thread(target=srv.shutdown, daemon=True).start()
            self.reply({})
        def log_message(self, *a): pass

    try: srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), H)
    except OSError: srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    url = f"http://127.0.0.1:{srv.server_address[1]}/"; print(f"MRT3 client running at {url}  (Ctrl-C to quit)", flush=True)
    try: RUNNING.write_text(url)
    except OSError: pass
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        if browser: webbrowser.open(url)
        srv.serve_forever()
    except KeyboardInterrupt: pass
    stuck = threading.Timer(3, os._exit, (0,)); stuck.daemon = True; stuck.start()      # a wedged device must not block quitting
    RUNNING.unlink(missing_ok=True); devices.stop()


def already_open():
    """The address of a client that is already running, or None."""
    try:
        url = RUNNING.read_text().strip()
        if url.startswith("http://127.0.0.1:") and urllib.request.urlopen(url + "ping", timeout=1).read() == b"mrt3-client": return url
    except (OSError, ValueError): pass


if __name__ == "__main__":
    a = argparse.ArgumentParser(description="MRT3 thin client")
    a.add_argument("--server", help="address of the MRT3 server; remembered for next time"); a.add_argument("--port", type=int, default=8765)
    a.add_argument("--ui-port", type=int, default=8766); a.add_argument("--no-browser", action="store_true"); a = a.parse_args()
    if url := already_open():
        print(f"MRT3 client is already running at {url}"); a.no_browser or webbrowser.open(url); sys.exit()
    settings = dict(DEFAULTS)
    try: settings.update(clean(json.loads(SAVE.read_text())))
    except (OSError, ValueError, AttributeError): pass
    if a.server: settings["server"] = a.server if a.port == 8765 else f"{address(a.server)[0]}:{a.port}"; save(settings)
    sys.setswitchinterval(.0005); gc.collect(); gc.freeze()       # keep other threads from holding up the audio callbacks
    engine = Engine(*address(settings["server"], a.port), settings)
    ui(engine, Devices(engine), a.ui_port, not a.no_browser)
