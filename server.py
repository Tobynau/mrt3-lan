"""MRT3 streaming server: UDP audio in, accompaniment out, one 40 ms frame at a time.

Packet: magic 'M3', type u8, part u8, session u32, frame u32 (little endian), payload.
  1 audio up    320 stereo int16 samples; 6 parts make one 1920-sample frame
  2 audio down  same layout. The reply to input frame k is to be heard at frame k + LEAD
  3 control     JSON, resent by the client twice a second (so a lost one does not matter)
  4 status      JSON
The same port number over TCP serves the Mac client script and its installer.
"""
import dataclasses, functools, http.server, json, logging, os, pathlib, socket, struct, threading, time
from collections import deque
import numpy as np
import jax, jax.numpy as jnp

PORT = int(os.environ.get("MRT_PORT", 8765))
HERE = pathlib.Path(__file__).parent
FRAME, PART, PARTS, LEAD = 1920, 320, 6, 6
HDR = struct.Struct("<2sBBII")
logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
logging.getLogger("absl").setLevel(logging.ERROR)
log = logging.getLogger("mrt"); log.setLevel(logging.INFO)
jax.config.update("jax_compilation_cache_dir", str(HERE / "jax-cache"))

import flax.traverse_util as tu
import safetensors.numpy as stn
import sequence_layers.jax as sl
from magenta_rt import musiccoca, paths
from magenta_rt.config import INPUT_SPECTROSTREAM, MUSICCOCA, ROLE, ROLE_NAMES
from magenta_rt.jax import model as models, spectrostream as ss, system

# The upstream encoder's shape check admits only mono although the network is stereo.
_stft = ss.spectrostream_stft_config
def _stereo_stft(*a, **k):
    cfg = _stft(*a, **k)
    layers = [dataclasses.replace(l, expected_input_spec=sl.ShapeDType((481, 2), jnp.complex64))
              if isinstance(l, sl.Lambda.Config) else l for l in cfg.layers]
    return dataclasses.replace(cfg, layers=layers)
ss.spectrostream_stft_config = _stereo_stft


class Model:
    """Encoder + MRT3 + decoder compiled into a single per-frame step."""

    def __init__(self):
        t0 = time.time()
        self.cfgs = models.get_model_class("mrt3_base")()
        flat = {}
        for k, v in stn.load_file(str(paths.checkpoints_dir() / "mrt3_base.safetensors")).items():
            half = v.dtype == np.float32 and v.ndim >= 2 and "soundstream" not in k   # needed for real time
            flat[tuple(k.split("/"))] = jax.device_put(v.astype(jnp.bfloat16) if half else v)
        self.params = tu.unflatten_dict(flat)
        codec = functools.partial(ss.stft_spectrostream_40ms_generic_48khz_stereo_config, use_unique_codes=False)
        self.sampler = system.MagentaRTSampler.Config(
            depthformer=self.cfgs.depthformer_config(),
            spectrostream=codec(rvq_truncation_level=self.cfgs.spectrostream.rvq_truncation_level)).make()
        n_in = INPUT_SPECTROSTREAM.rvq_truncation_level
        self.encoder = codec(rvq_truncation_level=n_in, encoded_truncation_level=n_in).make()
        self.enc_params = {"params": self.params["params"]["soundstream"]}
        self.width = sum(c.rvq_truncation_level for c in self.cfgs.input_configs)
        at = 0
        for c in self.cfgs.input_configs:
            if c.key == INPUT_SPECTROSTREAM.key: self.at = at
            at += c.rvq_truncation_level
        self.n_in = n_in
        enc_layer = lambda m: m.get_waveform_to_codes_layer()
        rngs = lambda key: {"params": jax.random.PRNGKey(42), "random": key}

        @jax.jit
        def init(params, enc_params, key):
            spec = jax.ShapeDtypeStruct([self.width], jnp.int32)
            gen = self.sampler.apply(params, 1, spec, constants={}, training=False, rngs=rngs(key),
                                     method=self.sampler.get_initial_state)
            enc = self.encoder.apply(enc_params, method=lambda m: enc_layer(m).get_initial_state(
                1, jax.ShapeDtypeStruct((2,), jnp.float32), training=False, constants={}))
            return enc, gen

        @functools.partial(jax.jit, donate_argnums=(5, 6))
        def step(params, enc_params, wav, cond, extra, enc, gen):
            first, constants = extra
            codes, enc = self.encoder.apply(enc_params, method=lambda m: enc_layer(m).step(
                sl.Sequence.from_values(wav[None]), enc, training=False, constants={}))
            tok = jnp.where(first, -1, codes.values[0, 0, :n_in]) + INPUT_SPECTROSTREAM.token_offset
            block = sl.Sequence.from_values(
                jax.lax.dynamic_update_slice(cond, tok.astype(jnp.int32), (self.at,))[None, None])
            out, gen, _ = self.sampler.apply(params, x=block, state=gen, constants=constants, training=False,
                                             rngs=rngs(jax.random.PRNGKey(0)), method=self.sampler.step_with_emits)
            return out.values[0], enc, gen

        self._init, self._step = init, step
        self.style_model = musiccoca.MusicCoCa()
        self.reset(0)
        c = self.conditioning(self.style("warm up"), "bass", 1.4, .6, 3.6)
        for _ in range(20): self.run(np.zeros((FRAME, 2), "f4"), c, 1.0, 30)
        log.info("model ready in %.0f s", time.time() - t0)

    def reset(self, seed=None):
        seed = time.time_ns() & 0x7FFFFFFF if seed is None else seed
        self.state = self._init(self.params, self.enc_params, jax.random.PRNGKey(seed)); self.first = True

    def run(self, wav, cond, temperature, top_k):
        extra = (self.first, {"temperature": jnp.array([temperature], jnp.float32), "top_k": jnp.array([top_k], jnp.int32)})
        out, *self.state = self._step(self.params, self.enc_params, wav, cond, extra, *self.state)
        self.first = False
        return np.asarray(out)

    @functools.lru_cache(64)
    def style(self, prompt):
        t = self.style_model.tokenize(self.style_model.embed(prompt, use_mapper=True)).tolist()
        return tuple((t[:6] + [-1] * 12)[:MUSICCOCA.rvq_truncation_level])   # 6 levels, as upstream

    def conditioning(self, style, role, cfg_style, cfg_audio, cfg_role):
        scales = {"musiccoca": cfg_style, "audio": cfg_audio, "role": cfg_role}; out = []
        for c in self.cfgs.input_configs:
            if c.key == MUSICCOCA.key: t = list(style)
            elif c.key == ROLE.key: t = [ROLE_NAMES.index(role) if role in ROLE_NAMES else -1]
            elif c.cfg_scale_keys: t = [system.discretize_cfg(scales[k], c.step, c.codebook_size - 1, c.cfg_min) for k in c.cfg_scale_keys]
            else: t = [-1] * c.rvq_truncation_level
            out += [x + c.token_offset for x in t]
        return np.array(out, np.int32)


def number(d, key, default, lo, hi):
    try: v = float(d.get(key, default))
    except (TypeError, ValueError): return default
    return min(hi, max(lo, v)) if v == v else default


class Server:
    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        self.sock.bind(("0.0.0.0", PORT))
        self.cv = threading.Condition(); self.model = None
        self.sid = None; self.addr = None; self.seen = 0.0; self.clear()
        self.ctl = {}; self.want_prompt = None; self.cond = None; self.applied = ""; self.prompt_ev = threading.Event()

    def clear(self):
        self.frames = {}; self.next = None; self.newest = -1; self.newest_at = 0.0
        self.lost = self.skipped = self.done = 0; self.ms = deque(maxlen=500)

    def receive(self):
        while True:
            try: data, addr = self.sock.recvfrom(4096)
            except OSError as e: log.warning("recv: %s", e); continue
            if len(data) < HDR.size: continue
            magic, kind, part, sid, frame = HDR.unpack_from(data)
            if magic != b"M3": continue
            now = time.monotonic(); body = data[HDR.size:]
            with self.cv:
                busy = self.sid not in (None, sid) and addr != self.addr and now - self.seen < 3
            if kind == 3:
                try: ctl = json.loads(body)
                except ValueError: continue
                if isinstance(ctl, dict):
                    if not busy: self.control(ctl)
                    self.status(addr, sid, ctl, busy)
            elif kind == 1 and not busy and self.model and part < PARTS and len(body) == PART * 4:
                with self.cv:
                    if sid != self.sid:
                        self.clear(); self.sid = sid; log.info("session %08x from %s", sid, addr[0])
                    self.addr, self.seen = addr, now
                    if self.next is None: self.next = frame
                    if self.next <= frame < self.next + 500:
                        self.frames.setdefault(frame, {})[part] = body
                        if frame > self.newest: self.newest, self.newest_at = frame, now
                        self.cv.notify()

    def control(self, c):
        prompt = str(c.get("prompt", ""))[:200].strip() or "funk bass"
        self.ctl = {"prompt": prompt, "role": c.get("role"), "style": number(c, "style", 1.4, -1, 4),
                    "audio": number(c, "audio", .6, 0, 2), "rolecfg": number(c, "rolecfg", 3.6, -1, 4),
                    "temp": number(c, "temp", 1, .1, 2), "topk": int(number(c, "topk", 30, 1, 1024)),
                    "reset": c.get("reset", 0), "echo": bool(c.get("echo"))}
        self.prompt_ev.set()

    def prompts(self):
        """Turns prompt text into style tokens off the audio path."""
        last = None
        while True:
            self.prompt_ev.wait(); self.prompt_ev.clear(); c = self.ctl
            key = (c["prompt"], str(c["role"]), c["style"], c["audio"], c["rolecfg"])
            if self.model is None or key == last: continue
            try:
                self.cond = self.model.conditioning(self.model.style(c["prompt"]), *key[1:]); self.applied = c["prompt"]; last = key
            except Exception: log.exception("prompt failed")

    def status(self, addr, sid, ctl, busy):
        ms = np.array(self.ms) if self.ms else np.zeros(1)
        s = {"ready": self.model is not None, "busy": busy, "t": ctl.get("t"), "prompt": self.applied, "frames": self.done,
             "lost": self.lost, "skipped": self.skipped, "ms50": round(float(np.percentile(ms, 50)), 1),
             "ms99": round(float(np.percentile(ms, 99)), 1), "lead": LEAD}
        self.send(HDR.pack(b"M3", 4, 0, sid, 0) + json.dumps(s).encode(), addr)

    def send(self, data, addr):
        try: self.sock.sendto(data, addr)
        except OSError as e: log.warning("send: %s", e)

    def take(self):
        """Next input frame, in order. A lost packet becomes silence, never a shift in time."""
        with self.cv:
            while True:
                now = time.monotonic()
                if self.sid is not None and now - self.seen > 3:
                    log.info("session %08x ended: %d frames, %d lost packets, %d skipped", self.sid, self.done, self.lost, self.skipped)
                    self.sid = None; self.clear()
                if self.sid is not None and self.next is not None and self.newest >= self.next:
                    if self.newest - self.next > 8:                       # hopelessly late: rejoin the present
                        self.skipped += self.newest - 1 - self.next; self.next = self.newest - 1
                        self.frames = {k: v for k, v in self.frames.items() if k >= self.next}
                    got = self.frames.get(self.next, {})
                    overdue = self.newest > self.next and (self.newest > self.next + 1 or now - self.newest_at > .02)
                    if len(got) == PARTS or overdue:
                        self.lost += PARTS - len(got); k = self.next; self.next += 1; self.frames.pop(k, None)
                        pcm = b"".join(got.get(i, bytes(PART * 4)) for i in range(PARTS))
                        return self.sid, self.addr, k, np.frombuffer(pcm, "<i2").reshape(FRAME, 2)
                self.cv.wait(.005 if self.newest >= (self.next or 0) and self.sid is not None else .5)

    def generate(self):
        current = None; resets = None
        while True:
            sid, addr, k, pcm = self.take(); c = self.ctl
            t0 = time.perf_counter()
            if sid != current or c.get("reset", 0) != resets:
                self.model.reset(); current, resets = sid, c.get("reset", 0)
            if self.cond is None: continue
            try: out = self.model.run(pcm.astype("f4") / 32768, self.cond, c["temp"], c["topk"])
            except Exception:
                log.exception("step failed"); os._exit(1)                  # systemd restarts with a clean GPU state
            if c["echo"]: out = pcm                                        # timing test: same path and load, known audio
            self.ms.append((time.perf_counter() - t0) * 1e3); self.done += 1
            raw = out.astype("<i2").tobytes(); n = PART * 4
            for p in range(PARTS): self.send(HDR.pack(b"M3", 2, p, sid, k) + raw[p * n:(p + 1) * n], addr)

    def serve(self):
        for f in (self.receive, self.prompts, web): threading.Thread(target=f, daemon=True).start()
        log.info("listening on %d, loading model", PORT)
        self.model = Model(); self.prompt_ev.set() if self.ctl else None
        self.generate()


def web():
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            f = HERE / {"/": "mrt3_client.py", "/mrt3_client.py": "mrt3_client.py", "/install_mac.sh": "install_mac.sh"}.get(self.path, "-")
            ok = f.is_file(); body = f.read_bytes() if ok else b"not found"
            self.send_response(200 if ok else 404); self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        def log_message(self, *a): pass
    http.server.ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()


if __name__ == "__main__": Server().serve()
