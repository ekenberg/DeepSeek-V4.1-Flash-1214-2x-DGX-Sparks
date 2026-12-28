#!/usr/bin/env python3
"""A/B check for the vision sidecar's caches: send the same images several times, time each pass and
compare the bytes that come back.

It talks to the sidecar directly (the protocol at the top of tools/vision/vision_encoder.py), so the
language model is not involved and nothing else on the pair changes. Standard library only; run it on
the head.

    python3 tools/cache_ab.py                        # sidecar on the head (127.0.0.1:18950)
    python3 tools/cache_ab.py 192.168.100.11:18950   # sidecar on the worker (VISION_ON_WORKER=1): the
                                                     # address in start.sh's "Vision sidecar:" line
    python3 tools/cache_ab.py --pause 100            # wait between passes, past VISION_IDLE_UNLOAD_S

A: VISION_DISK_CACHE_GIB=0, ./start.sh vision, run this.   Every pass takes the full encoding time.
B: VISION_DISK_CACHE_GIB=16, ./start.sh vision, run this.  Pass 1 encodes (or is fast already when an
   earlier run stored these images); later passes are served from disk, also after the pause and after
   another ./start.sh vision. The "rows sha256" column must be the same in A and B: the model is given
   the same bytes.

The images are generated here from --seed, so every run with the same arguments sends the same bytes.
Use another --seed for images that no cache has seen.
"""

import argparse
import base64
import hashlib
import json
import random
import socket
import struct
import sys
import time
import zlib


COLOURS = {"black": "000000", "blue": "0000ff", "green": "00ff00", "red": "ff0000", "white": "ffffff",
           "yellow": "ffff00"}


def picture(width, height, seed, block=32):
    """A deterministic RGB picture as PNG bytes, and the name of its colour: a rectangle in one of COLOURS
    on grey squares. Every seed gives other squares, so no two pictures are the same bytes."""
    rnd = random.Random(seed)
    colour = rnd.choice(sorted(COLOURS))
    rows = []
    for _ in range(0, height, block):
        row = b"".join(bytes([rnd.randrange(96, 160)]) * (3 * block) for _ in range(0, width, block))
        rows.append(row[: 3 * width])
    rows = [bytearray(rows[y // block]) for y in range(height)]
    w, h, edge = width // 2, height // 2, max(1, height // 100)
    left, top = (width - w) // 2, (height - h) // 2
    for y in range(top - edge, top + h + edge):
        rows[y][3 * (left - edge): 3 * (left + w + edge)] = bytes.fromhex("282828") * (w + 2 * edge)
    for y in range(top, top + h):
        rows[y][3 * left: 3 * (left + w)] = bytes.fromhex(COLOURS[colour]) * w
    raw = b"".join(b"\0" + bytes(row) for row in rows)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    return png, colour


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        part = sock.recv(min(1 << 20, n - len(buf)))
        if not part:
            raise ConnectionError("the sidecar closed the connection")
        buf += part
    return bytes(buf)


def encode(addr, images, timeout):
    """One request with all the images: (seconds, reply header, the rows of all images)."""
    request = json.dumps({"images": [{"data": base64.b64encode(i).decode()} for i in images]}).encode()
    host, _, port = addr.rpartition(":")
    t0 = time.monotonic()
    with socket.create_connection((host, int(port)), timeout=timeout) as sock:
        sock.sendall(struct.pack("<I", len(request)) + request)
        (n,) = struct.unpack("<I", recv_exact(sock, 4))
        header = json.loads(recv_exact(sock, n))
        (m,) = struct.unpack("<Q", recv_exact(sock, 8))
        rows = recv_exact(sock, m)
    return time.monotonic() - t0, header, rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("addr", nargs="?", default="127.0.0.1:18950", help="the sidecar's host:port")
    p.add_argument("--images", type=int, default=20)
    p.add_argument("--size", default="1280x800", help="WIDTHxHEIGHT of each image")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--passes", type=int, default=3)
    p.add_argument("--pause", type=float, default=0, help="seconds to wait before each pass after the first")
    p.add_argument("--timeout", type=float, default=600)
    a = p.parse_args()

    width, height = (int(x) for x in a.size.lower().split("x"))
    images = [picture(width, height, f"{a.seed}:{i}")[0] for i in range(a.images)]
    print(f"sidecar {a.addr}: {a.images} images of {width}x{height}, seed {a.seed}, "
          f"{sum(map(len, images)) / 2**20:.1f} MiB as PNG")
    print("pass  seconds  image tokens  rows MiB  rows sha256")
    seconds, digests = [], []
    for n in range(1, a.passes + 1):
        if n > 1 and a.pause > 0:
            print(f"      waiting {a.pause:.0f} s")
            time.sleep(a.pause)
        took, header, rows = encode(a.addr, images, a.timeout)
        if not header.get("ok"):
            sys.exit(f"the sidecar refused the request: {header.get('error')}")
        seconds.append(took)
        digests.append(hashlib.sha256(rows).hexdigest())
        print(f"{n:4d}  {took:7.2f}  {sum(i['rows'] for i in header['images']):12d}  {len(rows) / 2**20:8.1f}  {digests[-1][:16]}")
    same = len(set(digests)) == 1
    print(f"all passes returned the same bytes: {'yes' if same else 'NO'}")
    if a.passes > 1:
        print(f"pass 1 {seconds[0]:.2f} s, last pass {seconds[-1]:.2f} s: {seconds[0] / max(seconds[-1], 1e-9):.1f}x")
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
