"""Echoes audio back with the MRT3 server's protocol, for testing the client without a GPU.

  python fake_server.py --port 9765 --delay 40 --jitter 10 --loss 1
Same framing and session rules as server.py: the reply to frame k carries the audio of frame k.
"""
import argparse, heapq, json, random, socket, struct, threading, time
import numpy as np

FRAME, PART, PARTS, LEAD = 1920, 320, 6, 6
HDR = struct.Struct("<2sBBII")


class FakeServer:
    def __init__(self, port=0, delay=40, jitter=0, loss=0, loss_back=None, not_ready=0, busy=False, takeover=False, seed=1):
        """delay and jitter in ms, loss in % each way (loss_back: a different figure for replies), not_ready in s; takeover: a new session from the same address replaces the old."""
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); self.sock.bind(("127.0.0.1", port)); self.port = self.sock.getsockname()[1]
        self.sock.settimeout(.1); self.delay, self.jitter, self.loss, self.loss_back, self.busy, self.takeover = delay, jitter, loss, loss if loss_back is None else loss_back, busy, takeover
        self.ready_at = time.monotonic() + not_ready; self.rng = random.Random(seed); self.cv = threading.Condition(); self.heap = []; self.order = 0
        self.sid = self.addr = None; self.seen = 0.0; self.clear(); self.ctl = {}; self.sessions = 0; self.open = True
        self.threads = [threading.Thread(target=f, daemon=True) for f in (self.receive, self.sender)]; [t.start() for t in self.threads]

    def clear(self): self.frames = {}; self.next = None; self.done = self.lost = 0

    def close(self):
        self.open = False
        with self.cv: self.cv.notify()
        for t in self.threads: t.join()
        self.sock.close()

    def receive(self):
        while self.open:
            try: data, addr = self.sock.recvfrom(4096)
            except OSError: continue
            if len(data) < HDR.size: continue
            magic, kind, part, sid, k = HDR.unpack_from(data); body = data[HDR.size:]; now = time.monotonic()
            if magic != b"M3": continue
            if self.sid is not None and now - self.seen > 3: self.sid = None; self.clear()
            busy = self.busy or (self.sid not in (None, sid) and not (self.takeover and addr == self.addr))
            if kind == 3:
                c = json.loads(body)
                if not busy: self.ctl = c
                self.sock.sendto(HDR.pack(b"M3", 4, 0, sid, 0) + json.dumps({"ready": now >= self.ready_at, "busy": busy, "t": c.get("t"),
                    "prompt": c.get("prompt"), "frames": self.done, "lost": self.lost, "skipped": 0, "ms50": self.delay, "ms99": self.delay + self.jitter, "lead": LEAD}).encode(), addr)
            elif kind == 1 and not busy and now >= self.ready_at and part < PARTS and len(body) == PART * 4 and self.rng.random() * 100 >= self.loss:
                if sid != self.sid: self.clear(); self.sid = sid; self.sessions += 1
                self.addr, self.seen = addr, now
                if self.next is None: self.next = k
                if k >= self.next: self.frames.setdefault(k, {})[part] = body
                while self.frames and (len(self.frames.get(self.next, {})) == PARTS or max(self.frames) > self.next + 1): self.reply(now)

    def reply(self, now):
        got = self.frames.pop(self.next, {}); self.lost += PARTS - len(got); self.done += 1
        due = now + (self.delay + self.rng.random() * self.jitter) / 1000
        with self.cv:
            for p in range(PARTS):
                if self.rng.random() * 100 >= self.loss_back:
                    self.order += 1; heapq.heappush(self.heap, (due, self.order, HDR.pack(b"M3", 2, p, self.sid, self.next) + got.get(p, bytes(PART * 4)), self.addr))
            self.cv.notify()
        self.next += 1

    def sender(self):
        while self.open:
            with self.cv:
                wait = self.heap[0][0] - time.monotonic() if self.heap else 1
                if wait > 0: self.cv.wait(wait); continue
                _, _, data, addr = heapq.heappop(self.heap)
            self.sock.sendto(data, addr)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--port", type=int, default=9765); a.add_argument("--delay", type=float, default=40); a.add_argument("--jitter", type=float, default=0)
    a.add_argument("--loss", type=float, default=0, help="percent, each way"); a.add_argument("--not-ready", type=float, default=0, help="seconds of 'model is loading'")
    a.add_argument("--busy", action="store_true"); a.add_argument("--takeover", action="store_true"); s = FakeServer(**vars(a.parse_args()))
    print(f"echoing on 127.0.0.1:{s.port}", flush=True)
    while True: time.sleep(1)
