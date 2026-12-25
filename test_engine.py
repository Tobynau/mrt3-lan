"""Runs the client engine against fake_server.py with simulated sound devices, each on its own clock.
usage: test_engine.py [case ...]      (no sound devices or network needed; all cases take about four minutes)

Lag is measured in true time: when each output sample leaves the simulated DAC, against when it entered the ADC."""
import sys, time, threading, numpy as np
sys.dont_write_bytecode = True
import mrt3_client as c
from fake_server import FakeServer

SR = 48000
rng = np.random.default_rng(0)
_f = np.fft.rfft(rng.standard_normal(SR * 40)); _f[int(3000 * 40):] = 0; NOISE = np.fft.irfft(_f); NOISE = (NOISE / np.abs(NOISE).max() * .8).astype("f4")
TONE = (.3 * np.sin(2 * np.pi * 220 * np.arange(SR * 40) / SR)).astype("f4")


def run(secs=10, bin=256, bout=256, ppm_in=0, ppm_out=0, chans=2, src=NOISE, server={}, settings={}, at={}, drops=(), jit=0, ts_jit=0, leak=0):
    """at: {second: fn(engine, server_box)}; drops: (second, length) of input that never arrives; leak: how much of the output the microphone hears, 10 ms later; jit: ms of callback lateness."""
    box = [FakeServer(**server)]; s = dict(c.DEFAULTS, **settings); e = c.Engine("127.0.0.1", box[0].port, s)
    t = time.time()
    while not (e.stats()["connected"] and (e.stats()["ready"] or e.stats()["busy"])) and time.time() - t < 10: time.sleep(.05)
    e.start_session(); fi, fo = SR * (1 + ppm_in / 1e6), SR * (1 + ppm_out / 1e6)
    played = np.interp(np.arange(int(secs * fi)) / fi * SR, np.arange(len(src)), src).astype("f4")      # as the input's own clock samples it
    base = time.monotonic() + .1; out, cost = [], {"in": [], "out": []}; r = np.random.default_rng(1)
    def mic():
        for i in range(int(secs * fi / bin)):
            t0 = i * bin / fi; x = played[i * bin:(i + 1) * bin]
            if any(a <= t0 < a + d for a, d in drops): continue
            time.sleep(max(0, base + t0 + bin / fi + .003 + r.random() * jit / 1e3 - time.monotonic()))
            if leak:
                heard = np.concatenate(out[-60:]) if out else np.zeros((0, 2)); j = i * bin - 480 - max(0, len(out) - 60) * bout + np.arange(bin); ok = (j >= 0) & (j < len(heard))
                x = x.copy(); x[ok] += leak * heard[j[ok], 0]
            k = time.perf_counter(); e.on_input(np.repeat(x[:, None], chans, 1), base + t0 + (r.random() - .5) * ts_jit / 1e3); cost["in"].append(time.perf_counter() - k)
    def spk():
        for i in range(int(secs * fo / bout)):
            t0 = i * bout / fo; time.sleep(max(0, base + t0 - .003 - bout / fo + r.random() * jit / 1e3 - time.monotonic()))
            k = time.perf_counter(); out.append(e.on_output(bout, base + t0 + (r.random() - .5) * ts_jit / 1e3)); cost["out"].append(time.perf_counter() - k)
    def events():
        for sec, fn in sorted(at.items()): time.sleep(max(0, base + sec - time.monotonic())); fn(e, box)
    T = [threading.Thread(target=f) for f in (mic, spk, events)]; [q.start() for q in T]; [q.join() for q in T]
    y = np.concatenate(out); y = np.interp(np.arange(int(secs * SR) - bout) / SR * fo, np.arange(len(y)), y[:, 0]).astype("f4")   # back to true time
    st = e.stats(); st["cost"] = {k: (round(np.median(v) * 1e6), round(np.percentile(v, 99) * 1e6)) for k, v in cost.items()}; st["sessions"] = box[0].sessions; st["back"] = e.q.back * 1e3
    box[0].close(); return y, st


def lag(y, sec, x=NOISE, width=1.5, lim=SR // 2):
    """ms by which y trails x around time sec, and the correlation there."""
    i, m = int(sec * SR), int(width * SR); a = y[i:i + m].astype("f8"); m = len(a); b = x[max(0, i - lim):i + m].astype("f8")
    r = np.fft.irfft(np.fft.rfft(b, 1 << 18) * np.fft.rfft(a, 1 << 18).conj())[:len(b) - m + 1]; k = int(r.argmax()); p = 0.0
    if 0 < k < len(r) - 1: u, v, w = r[k - 1:k + 2]; p = .5 * (u - w) / (u - 2 * v + w)
    return (min(i, lim) - k - p) / SR * 1e3, float(r[k] / (np.linalg.norm(a) * np.linalg.norm(b[k:k + m]) + 1e-9))


silent = lambda y, a, b: 100 * float((np.abs(y[int(a * SR):int(b * SR)]) < 1e-6).mean())
click = lambda y, a, b: float(np.abs(np.diff(y[int(a * SR):int(b * SR)], 2)).max())      # second difference: 0.0003 for the tone itself, 0.0094 for two crossing fades, up to 0.3 for a cut
FAILED = []


def check(name, ok, text): print(f"{'ok  ' if ok else 'FAIL'} {name:26s} {text}", flush=True); ok or FAILED.append(name)


def aligned(name, y, st, times, want=240, tol=.5, corr=.99):
    v = [lag(y, t) for t in times]
    check(name, all(abs(a - want) < tol and b > corr for a, b in v), " ".join(f"{t}s:{a:.2f}ms/{b:.3f}" for t, (a, b) in zip(times, v)) +
          f"  spare {st['spare']}/{st['sparemin']} late {st['late']} resyncs {st['jumps']} silent {silent(y, 2, len(y) / SR):.2f}% cost us in {st['cost']['in']} out {st['cost']['out']}")


def restart(e, box, secs=1.5):
    p = box[0].port; box[0].close(); time.sleep(secs); box[0] = FakeServer(port=p)


def blocks():
    for bi, bo in ((64, 64), (256, 256), (2048, 2048), (64, 2048), (2048, 64), (441, 1024)): aligned(f"blocks {bi}/{bo}", *run(6, bi, bo), (2, 4))
def drift():
    for a, b in ((200, 0), (-200, 0), (0, 200), (0, -200), (200, -200)): aligned(f"drift in{a:+d} out{b:+d}", *run(12, ppm_in=a, ppm_out=b), (2, 6, 10), tol=.7, corr=.95)      # a steady offset under 1 ms, not a creep
def loss():
    aligned("1% loss each way", *run(12, server={"loss": 1, "jitter": 10}), (2, 6, 10), corr=.95)
    y, st = run(12, src=TONE, server={"loss_back": 1}); check("1% replies lost: no clicks", click(y, 2, 11.9) < .012 and silent(y, 2, 11.9) < 5, f"largest step {click(y, 2, 11.9):.5f}, silent {silent(y, 2, 11.9):.2f}%")
def jitter(): aligned("callback+timestamp jitter", *run(10, jit=3, ts_jit=1, server={"jitter": 40}), (2, 5, 8), corr=.95)
def late():
    y, st = run(6, server={"delay": 300}); check("server too slow", st["late"] > 50 and st["sparemin"] < 0 and silent(y, 2, 5.9) > 99, f"late {st['late']} worst {st['sparemin']} silent {silent(y, 2, 5.9):.0f}%")
def server_restart():
    y, st = run(12, at={4: restart}); aligned("server restart", y, st, (2, 7, 10)); check("  gap while away", 0 < silent(y, 3, 7) < 60, f"silent {silent(y, 3, 7):.0f}% of 3-7 s")
def loading():
    y, st = run(8, server={"not_ready": 1}); aligned("model loading first", y, st, (3, 6))
    y, st = run(3, server={"busy": True}); check("server busy", st["busy"] and silent(y, 0, 2.9) == 100, f"busy {st['busy']} silent {silent(y, 0, 2.9):.0f}%")
def dropouts():
    y, st = run(16, drops=((4, .5), (9, .008), (11, .03)), settings={}); aligned("input dropouts .5s 8ms 30ms", y, st, (2, 6.5, 14.4))
def through():
    y, st = run(8, settings={"through": True}); a = y - np.interp(np.arange(len(y)) - (.24 + st["back"] / 1e3) * SR, np.arange(len(NOISE)), NOISE); g = lag(a, 4, lim=9000)
    check("through: both heard", abs(g[0] - st["back"]) < .5 and g[1] > .95, f"dry at {g[0]:.2f} ms corr {g[1]:.3f}, delay {st['back']:.1f} ms")
    y, st = run(8, 1024, 1024, settings={"through": True}); a = y - np.interp(np.arange(len(y)) - (.24 + st["back"] / 1e3) * SR, np.arange(len(NOISE)), NOISE); g = lag(a, 4, lim=9000)
    check("through: 1024 buffers", abs(g[0] - st["back"]) < .5 and g[1] > .95, f"dry at {g[0]:.2f} ms corr {g[1]:.3f}, delay {st['back']:.1f} ms")
    on = lambda v: (lambda e, b: e.s.update(through=v)); y, st = run(9, src=TONE, at={3: on(True), 5: on(False), 6: on(True), 7: on(False)})
    check("through: no clicks", click(y, 2, 8.9) < .012 and silent(y, 2, 8.9) < 1, f"largest step {click(y, 2, 8.9):.5f}")
def nudge():
    y, st = run(9, settings={}, at={4: lambda e, b: e.s.update(nudge=-50)}); v = lag(y, 2)[0], lag(y, 6)[0]; check("nudge -50 plays earlier", abs(v[0] - 240) < .5 and abs(v[1] - 190) < .5, f"{v[0]:.2f} -> {v[1]:.2f} ms")
def echo():
    def left(y, a, b):                                            # what is heard besides the one wanted copy, in dB below it
        i, j = int(a * SR), int(b * SR); w = np.interp(np.arange(i, j) - .24 * SR, np.arange(len(NOISE)), NOISE); return 20 * np.log10(np.std(w) / np.std(y[i:j] - w))
    # 240 ms of path is 1440 unknowns in this 3 kHz noise; 10 s of it gives 60000 samples, so about 16 dB is the most any such filter can reach.
    off, st = run(16, leak=.5); on, so = run(16, leak=.5, settings={"echo": True}); clean, sc = run(12, settings={"echo": True})
    check("speaker leak cancelled", left(on, 12, 15) > max(11, left(off, 12, 15) + 6), f"own sound left, dB down: off {left(off, 12, 15):.1f}, on {left(on, 12, 15):.1f}; cost us in {so['cost']['in']}")
    check("no leak: input unharmed", left(clean, 8, 11) > 13, f"error {left(clean, 8, 11):.1f} dB down")
def mono(): aligned("mono input", *run(6, chans=1), (2, 4))
def sessions():
    new = lambda e, b: e.start_session()
    y, st = run(10, at={3: new}); check("new session, old rule", lag(y, 8)[1] > .99 and st["sessions"] == 2, f"lag {lag(y, 8)[0]:.2f} silent 3-8 s {silent(y, 3, 8):.0f}%")
    y, st = run(10, at={3: new}, server={"takeover": True}); check("new session, takeover", lag(y, 8)[1] > .99 and st["sessions"] == 2, f"lag {lag(y, 8)[0]:.2f} silent 3-8 s {silent(y, 3, 8):.0f}%")
    stop = threading.Event(); errs = []
    def storm(e, b):
        def hit():
            while not stop.is_set():
                try: e.start_session(); e.stats()
                except Exception as x: errs.append(repr(x))
        T = [threading.Thread(target=hit) for _ in range(2)]; [t.start() for t in T]; time.sleep(2); stop.set(); [t.join() for t in T]
    y, st = run(10, at={2: storm}, server={"takeover": True}); check("start_session under load", not errs and lag(y, 8)[1] > .99, f"errors {len(errs)} {errs[:1]} then lag {lag(y, 8)[0]:.2f}")


if __name__ == "__main__":
    cases = [blocks, drift, loss, jitter, late, server_restart, loading, dropouts, through, nudge, echo, mono, sessions]
    for f in cases:
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]: f()
    print("FAILED: " + ", ".join(FAILED) if FAILED else "all passed"); sys.exit(bool(FAILED))
