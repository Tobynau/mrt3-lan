"""Streams a WAV through the real client engine and server, with simulated sound devices.
usage: test_client.py SERVER in.wav out.wav SECONDS [echo] [drift_ppm]"""
import sys, time, wave, threading, numpy as np
sys.dont_write_bytecode = True
import mrt3_client as c
host, src, dst, secs = *sys.argv[1:4], float(sys.argv[4]); echo = "echo" in sys.argv
ppm = next((float(a) for a in sys.argv[5:] if a.lstrip("-").isdigit()), 0)
w = wave.open(src); x = np.frombuffer(w.readframes(int(48000 * secs)), "<i2").reshape(-1, 2).astype("f4") / 32768
s = dict(c.DEFAULTS, prompt="warm electric piano chords", role="other"); e = c.Engine(*c.address(host), s)
if echo: e.extra = {"echo": True}
t = time.time()
while not (e.stats()["ready"] and e.server.get("prompt") == s["prompt"]) and time.time() - t < 60: time.sleep(.2)
print("ready", e.stats()["ready"], "prompt", e.server.get("prompt"), "rtt", e.rtt); e.start_session()
B, LIN, LOUT, out = 480, .012, .018, []
base = time.monotonic() + .2; n_blocks = len(x) // B
def mic():
    for i in range(n_blocks):
        at = base + (i + 1) * B / 48000; time.sleep(max(0, at + LIN - time.monotonic())); e.on_input(x[i*B:(i+1)*B], base + i * B / 48000)
def spk():
    fs = 48000 * (1 + ppm / 1e6)
    for i in range(int(n_blocks * fs / 48000)):
        dac = base + i * B / fs; time.sleep(max(0, dac - LOUT - time.monotonic())); out.append(e.on_output(B, dac))
T = [threading.Thread(target=f) for f in (mic, spk)]; [q.start() for q in T]; [q.join() for q in T]
print(e.stats())
y = np.concatenate(out); m = min(len(x), len(y)); a, b = x[:m].mean(1), y[:m].mean(1)
def lag(a, b, lim):
    k = len(a); r = np.fft.irfft(np.fft.rfft(a, 2*k).conj() * np.fft.rfft(b, 2*k)); r = np.concatenate([r[-lim:], r[:lim+1]])
    return (int(r.argmax()) - lim) / 48, float(r.max() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
if echo:
    for lo in range(1, int(m / 48000) - 4, 5): print("t=%2ds echo lag %.2f ms (want 240), corr %.3f" % ((lo,) + lag(a[lo*48000:(lo+4)*48000], b[lo*48000:(lo+4)*48000], 24000)))
print("out rms/2s", [round(float(np.sqrt((y[i:i+96000]**2).mean())), 3) for i in range(0, m, 96000)], "silent after 2 s: %.2f%%" % (100 * (np.abs(y[96000:m]).max(1) == 0).mean()))
with wave.open(dst, "wb") as o: o.setnchannels(2); o.setsampwidth(2); o.setframerate(48000); o.writeframes((np.concatenate([y[:m]]) * 32767).astype("<i2").tobytes())
