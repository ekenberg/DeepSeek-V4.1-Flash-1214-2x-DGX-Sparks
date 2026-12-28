#!/usr/bin/env python3
"""Tests for the vision sidecar's disk cache (disk_cache.py, VISION_DISK_CACHE_GIB) and for its two checks,
tools/cache_ab.py and tools/chat_ab.py.

Plain host Python: no GPU, PyTorch or Pillow. The encoder is loaded with the stubs of test_vision_cache.py.

    python3 tools/vision/test_disk_cache.py
"""

import base64
import hashlib
import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from disk_cache import DiskCache  # noqa: E402
from test_vision_cache import ENCODER_PATH, _FakeSpan, _FakeTypes, _load_encoder  # noqa: E402

GRID = [2, 4, 1, 2]


def span(tag, size=1000):
    return bytes([tag]) * size


class DiskCacheTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self.addCleanup(self._tmp.cleanup)
        self.said = []

    def cache(self, max_bytes=1 << 20, identity="aaaa"):
        return DiskCache(self.root, max_bytes, identity, self.said.append)

    def test_a_stored_span_comes_back_also_after_a_restart(self):
        c = self.cache()
        self.assertIsNone(c.get("img"))
        self.assertTrue(c.put("img", 7, GRID, span(1)))
        self.assertEqual(c.get("img"), (7, GRID, span(1)))
        self.assertEqual(self.cache().get("img"), (7, GRID, span(1)))  # a new process, the same directory

    def test_the_size_is_bounded_and_the_least_recently_used_go_first(self):
        c = self.cache(max_bytes=3500)  # room for three spans of 1000 bytes and their headers
        for name in "abc":
            c.put(name, 1, GRID, span(ord(name)))
        os.utime(os.path.join(c.dir, "a.span"), (1, 1))  # as if a, b, c were stored long ago, in this order
        os.utime(os.path.join(c.dir, "b.span"), (2, 2))
        os.utime(os.path.join(c.dir, "c.span"), (3, 3))
        c = self.cache(max_bytes=3500)
        self.assertIsNotNone(c.get("a"))  # used: now the most recent
        c.put("d", 1, GRID, span(4))      # one must go: b
        self.assertIsNone(c.get("b"))
        for name in "acd":
            self.assertIsNotNone(c.get(name), name)
        self.assertLessEqual(c.bytes, 3500)
        self.assertEqual([line for line in self.said if "full" in line],
                         ["disk cache: full at 0.00 GiB, removed the 1 least recently used"])
        on_disk = sum(e.stat().st_size for e in os.scandir(c.dir))
        self.assertEqual(on_disk, c.bytes)
        c = self.cache(max_bytes=3500)    # the order of use is kept across a restart: a is the oldest now
        c.put("e", 1, GRID, span(5))
        self.assertIsNone(c.get("a"))
        self.assertIsNotNone(c.get("c"))

    def test_a_lower_limit_at_restart_evicts(self):
        c = self.cache()
        for name in "abc":
            c.put(name, 1, GRID, span(ord(name)))
        c = self.cache(max_bytes=1500)
        self.assertEqual(len(c.files), 1)
        self.assertEqual(len(os.listdir(c.dir)), 1)

    def test_a_span_larger_than_the_cache_is_not_stored(self):
        c = self.cache(max_bytes=500)
        self.assertFalse(c.put("big", 1, GRID, span(1)))
        self.assertEqual(os.listdir(c.dir), [])

    def test_a_damaged_file_is_a_miss_and_is_deleted(self):
        for damage in ("truncate", "flip", "garbage"):
            c = self.cache()
            c.put(damage, 1, GRID, span(1))
            path = os.path.join(c.dir, damage + ".span")
            data = open(path, "rb").read()
            with open(path, "wb") as f:
                f.write({"truncate": data[:-10], "flip": data[:-1] + b"\x00", "garbage": b"x"}[damage])
            self.assertIsNone(c.get(damage), damage)
            self.assertFalse(os.path.exists(path), damage)
            self.assertTrue(c.put(damage, 1, GRID, span(1)))  # and it can be stored again
            self.assertIsNotNone(c.get(damage))
        self.assertEqual(len(self.said), 3)

    def test_another_encoder_identity_starts_empty_and_removes_the_old_spans(self):
        old = self.cache(identity="aaaa")
        old.put("img", 1, GRID, span(1))
        os.mkdir(os.path.join(self.root, "not-ours"))
        new = self.cache(identity="bbbb")
        self.assertIsNone(new.get("img"))
        self.assertEqual(sorted(os.listdir(self.root)), ["enc-bbbb", "not-ours"])

    def test_a_cache_emptied_by_hand_while_running_fills_again(self):
        c = self.cache()
        c.put("img", 1, GRID, span(1))
        shutil.rmtree(c.dir)
        self.assertIsNone(c.get("img"))
        self.assertEqual(c.bytes, 0)
        self.assertTrue(c.put("img", 1, GRID, span(1)))
        self.assertEqual(c.get("img"), (1, GRID, span(1)))

    def test_an_unfinished_write_is_removed_at_start(self):
        c = self.cache()
        open(os.path.join(c.dir, "img.span.tmp"), "wb").write(b"half")
        c = self.cache()
        self.assertEqual(os.listdir(c.dir), [])
        self.assertIsNone(c.get("img"))

    @unittest.skipIf(os.geteuid() == 0, "root writes to read-only directories")
    def test_a_directory_that_cannot_be_written_stores_nothing_and_raises_nothing(self):
        c = self.cache()
        os.chmod(c.dir, 0o500)
        self.addCleanup(os.chmod, c.dir, 0o700)
        self.assertFalse(c.put("img", 1, GRID, span(1)))
        self.assertIsNone(c.get("img"))
        self.assertEqual(c.bytes, 0)
        self.assertEqual(len(self.said), 1)


class EncoderWithDiskCacheTests(unittest.TestCase):
    """vision_encoder.handle() with the GPU encoder replaced by a counter."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self.addCleanup(self._tmp.cleanup)

    def encoder(self, *argv):
        mod = _load_encoder(["--model", str(ENCODER_PATH.parent), *argv])
        mod._disk = DiskCache(self.root, 1 << 30, "test", lambda *_: None)
        calls = []
        mod.fetch = lambda rec: base64.b64decode(rec["data"])
        mod.measure = lambda raw, max_n_token=None: (raw, _FakeTypes(8), tuple(GRID))

        def encode(raw, _types, grid):
            calls.append(raw)
            return _FakeSpan(8, hashlib.sha256(raw).digest() * 100), grid

        mod.encode = encode
        return mod, calls

    @staticmethod
    def request(*images):
        return {"images": [{"data": base64.b64encode(i).decode()} for i in images]}

    def test_an_image_is_encoded_once_across_idle_unload_and_restart(self):
        mod, calls = self.encoder()
        first = mod.handle(self.request(b"one", b"two"))
        self.assertEqual(len(calls), 2)
        self.assertEqual(mod.handle(self.request(b"one", b"two"))[1], first[1])
        mod._model = object()
        mod._last -= 10**6
        mod.a.idle_unload_s = 1
        self.assertTrue(mod.maybe_unload_idle())  # the weights go; the disk cache stays
        again = mod.handle(self.request(b"one", b"two", b"three"))
        self.assertEqual(len(calls), 3)
        self.assertEqual(again[1][:2], first[1])
        self.assertEqual([i["hash"] for i in again[0][:2]], [i["hash"] for i in first[0]])
        self.assertEqual([i["rows"] for i in again[0]], [8, 8, 8])

        restarted, calls = self.encoder()
        after = restarted.handle(self.request(b"one", b"two", b"three"))
        self.assertEqual(calls, [])
        self.assertEqual(after[1], again[1])
        self.assertEqual([(i["hash"], i["rows"], list(i["grid"])) for i in after[0]],
                         [(i["hash"], i["rows"], list(i["grid"])) for i in again[0]])

    def test_the_row_limit_holds_for_images_from_disk(self):
        mod, _ = self.encoder()
        mod.handle(self.request(b"one", b"two"))
        with self.assertRaises(mod.TooManyRows):
            mod.handle({**self.request(b"one", b"two"), "max_rows": 12})

    def test_with_the_memory_cache_a_disk_hit_is_read_once(self):
        mod, _ = self.encoder("--cache-mib", "1")
        mod.handle(self.request(b"one"))
        mod._cache_clear()
        reads = []
        get = mod._disk.get
        mod._disk.get = lambda name: reads.append(name) or get(name)
        mod.handle(self.request(b"one"))
        mod.handle(self.request(b"one"))
        self.assertEqual(len(reads), 1)

    def test_adaptive_caps_are_stored_apart(self):
        mod, calls = self.encoder("--adaptive-tokens", "--max-rows", "1024")
        mod.args.vision_max_n_token = 1024
        mod.handle(self.request(b"one"))            # cap 1024
        mod.handle(self.request(b"one", b"two"))    # cap 512: another encoding of the same image
        self.assertEqual(len(calls), 3)
        mod.handle(self.request(b"two", b"one"))
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(mod._disk.files), 3)

    def test_the_identity_follows_the_code_the_config_and_the_weights(self):
        mod, _ = self.encoder()
        model = Path(self.root, "model")
        model.mkdir()
        (model / "model.safetensors.index.json").write_text(
            '{"weight_map": {"vision.a": "s1.safetensors", "aligner.b": "s2.safetensors", "layers.0": "s3.safetensors"}}')
        for name in ("s1.safetensors", "s2.safetensors", "ip.py", "vision.py", "config.json"):
            (model / name).write_text(name)
        mod.a.model = str(model)
        mod.ip.__file__, mod._vision.__file__, mod._cfg_path = (str(model / n) for n in ("ip.py", "vision.py", "config.json"))
        base = mod._encoder_identity()
        self.assertEqual(base, mod._encoder_identity())
        seen = {base}
        for name in ("ip.py", "vision.py", "config.json", "s1.safetensors", "s2.safetensors"):
            (model / name).write_text(name + " changed")
            seen.add(mod._encoder_identity())
        self.assertEqual(len(seen), 6)
        (model / "s3.safetensors").write_text("not a vision shard")  # the language model's weights do not count
        self.assertIn(mod._encoder_identity(), seen)

    def test_cache_ab_against_the_sidecar_protocol(self):
        mod, calls = self.encoder()
        srv = mod.S(("127.0.0.1", 0), mod.H)
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        run = subprocess.run(
            [sys.executable, str(HERE.parent / "cache_ab.py"), "127.0.0.1:%d" % srv.server_address[1],
             "--images", "5", "--size", "96x64", "--passes", "3"],
            capture_output=True, text=True, timeout=60)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("all passes returned the same bytes: yes", run.stdout)
        self.assertEqual(len(calls), 5)  # pass 1 encoded; passes 2 and 3 came from disk


class ChatAbTests(unittest.TestCase):
    def test_chat_ab_sends_the_whole_conversation_each_turn(self):
        sys.path.insert(0, str(HERE.parent))
        from cache_ab import picture
        colours = [picture(96, 64, f"7:{turn}")[1] for turn in range(1, 5)]
        self.assertEqual(picture(96, 64, "7:1"), picture(96, 64, "7:1"))
        seen = []

        class Api(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                users = [m for m in body["messages"] if m["role"] == "user"]
                pictures = [part["image_url"]["url"] for m in users for part in m["content"] if part["type"] == "image_url"]
                seen.append((self.headers.get("Authorization"), pictures))
                reply = json.dumps({"choices": [{"message": {"content": f" {colours[len(users) - 1].title()}.\n"}}],
                                    "usage": {"prompt_tokens": 10 * len(users),
                                              "prompt_tokens_details": {"cached_tokens": 10 * len(users) - 10}}}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def log_message(self, *_):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), Api)
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        with tempfile.NamedTemporaryFile("w", suffix=".key") as key:
            key.write("# the key\nsecret\n")
            key.flush()
            run = subprocess.run(
                [sys.executable, str(HERE.parent / "chat_ab.py"), "--url", "http://127.0.0.1:%d" % srv.server_address[1],
                 "--api-key-file", key.name, "--turns", "4", "--size", "96x64", "--seed", "7"],
                capture_output=True, text=True, timeout=60, env={**os.environ, "API_KEY": ""})
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("colours named correctly: 4/4", run.stdout)
        self.assertEqual([len(pictures) for _, pictures in seen], [1, 2, 3, 4])
        self.assertEqual(seen[3][1][:3], seen[2][1])           # earlier pictures are sent again, unchanged
        self.assertEqual(len(set(seen[3][1])), 4)              # and every turn's picture is a new one
        self.assertEqual({auth for auth, _ in seen}, {"Bearer secret"})


if __name__ == "__main__":
    unittest.main()
