# MRT3 over the network

Runs Magenta RealTime 3 on a Linux GPU machine and plays along with live audio from a Mac on the same network.

**Not yet run on a Mac.** The client has only been tested on Linux with simulated sound devices.

## Server
Needs a recent AMD or NVIDIA GPU; only a Radeon RX 9070 XT has been tried. The model runs in half precision.
Install [magenta-realtime](https://github.com/magenta/magenta-realtime) from GitHub with JAX for your GPU, put the client and installer beside `server.py`, and run it.
On AMD set `GPU_MAX_HW_QUEUES=1`. `mrt3.service` is an example systemd unit. Port 8765, UDP and TCP.
There is no password, so keep it on a network you trust.

## Mac
Install [uv](https://docs.astral.sh/uv/), then, with your server's address for `SERVER`:

    curl -fsSL http://SERVER:8765/install_mac.sh | bash -s SERVER

Open **MRT3 Client** from `~/Applications` and allow the microphone and local network.

- **Ableton, Logic:** send the tracks to BlackHole, choose BlackHole under "Listen to" and your speakers or interface under "Play through".
- **Feedback:** the model must not hear itself, so never play through the device it listens to; with a microphone, use headphones.

Not affiliated with Google. The weights come from Hugging Face: `google/magenta-realtime-3`.
