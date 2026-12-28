#!/usr/bin/env python3
"""A chat that grows by one picture per turn, timed turn by turn: what the vision sidecar's caches do for
a real conversation.

Each turn adds a new picture, a coloured rectangle, and asks the model for its colour. As in any chat
client, the request of turn N carries the whole conversation, so the sidecar receives the pictures of turns
1..N again. Without a cache it encodes all N; with VISION_DISK_CACHE_GIB only the new one.

    python3 tools/chat_ab.py --api-key-file ~/.local/state/dsv41-tensorfold/api-key

A: VISION_DISK_CACHE_GIB=0, ./start.sh vision, run this.   The seconds grow with every turn.
B: VISION_DISK_CACHE_GIB=16, ./start.sh vision, run this.  The seconds stay level.
The model must name every colour in both: the "answer" column.

Every run is a new conversation (a fresh --session in the system prompt), so the engine's prompt cache of
an earlier run does not shorten this one. --seed picks the pictures: the same seed sends the same pictures
(B has them on disk after the first run), another seed sends pictures no cache has seen.
Standard library only. It uses one stream of the server and about 1,000 tokens of context per picture.
"""

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request

from cache_ab import COLOURS, picture

QUESTION = ("Which colour is the rectangle in the middle of this picture? Answer with one word: "
            + ", ".join(sorted(COLOURS)) + ".")


def api_key(path):
    key = os.environ.get("API_KEY", "").strip()
    if key in ("", "0", "1") and path:
        with open(os.path.expanduser(path)) as f:
            key = next((line.strip() for line in f if line.strip() and not line.startswith("#")), "")
    return key if key not in ("0", "1") else ""


def ask(url, key, model, messages, timeout):
    """One chat completion: (seconds, reply text, prompt tokens, prompt tokens taken from the prompt cache)."""
    body = {"model": model, "messages": messages, "max_tokens": 16, "temperature": 0,
            "chat_template_kwargs": {"thinking": False}}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    request = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), headers)
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as r:
            reply = json.loads(r.read())
    except urllib.error.HTTPError as e:
        sys.exit(f"HTTP {e.code}: {e.read().decode(errors='replace')[:500]}")
    seconds = time.monotonic() - t0
    usage = reply.get("usage") or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return seconds, (reply["choices"][0]["message"].get("content") or "").strip(), usage.get("prompt_tokens"), cached


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:" + os.environ.get("PORT", "8888"))
    p.add_argument("--api-key-file", metavar="PATH", help="the server's API key file; default: the API_KEY variable")
    p.add_argument("--model", default="deepseek-v4.1-flash-1214")
    p.add_argument("--turns", type=int, default=30)
    p.add_argument("--size", default="1920x1080", help="WIDTHxHEIGHT of each picture")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--session", default=None, help="a name for the conversation; default: a new one per run")
    p.add_argument("--timeout", type=float, default=900)
    a = p.parse_args()

    key = api_key(a.api_key_file)
    width, height = (int(x) for x in a.size.lower().split("x"))
    session = a.session or f"{int(time.time())}-{os.getpid()}"
    messages = [{"role": "system", "content": f"You name colours in pictures. Conversation {session}."}]
    print(f"{a.url}: {a.turns} turns, one new {width}x{height} picture per turn, seed {a.seed}, conversation {session}")
    print("turn  pictures  seconds  prompt tokens  from prompt cache  answer")
    total, right = 0.0, 0
    for turn in range(1, a.turns + 1):
        png, colour = picture(width, height, f"{a.seed}:{turn}")
        messages.append({"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}},
            {"type": "text", "text": QUESTION}]})
        seconds, text, prompt, cached = ask(a.url, key, a.model, messages, a.timeout)
        messages.append({"role": "assistant", "content": text})
        ok = text.lower().strip(".") == colour
        total += seconds
        right += ok
        print(f"{turn:4d}  {turn:8d}  {seconds:7.2f}  {prompt!s:>13}  {cached!s:>17}  "
              f"{colour if ok else f'WRONG: {text!r} for {colour}'}", flush=True)
    print(f"total {total:.1f} s, last turn {seconds:.2f} s, colours named correctly: {right}/{a.turns}")
    sys.exit(0 if right == a.turns else 1)


if __name__ == "__main__":
    main()
