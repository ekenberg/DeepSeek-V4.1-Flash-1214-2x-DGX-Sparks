"""Encoded image spans kept on disk for the vision sidecar (VISION_DISK_CACHE_GIB).

An image's span (its embedding rows) depends only on the image bytes and on the encoder. Encoding costs
GPU time (about 0.6 s for a full-size image on a DGX Spark); a chat sends every earlier image again with
each turn. This cache stores each span once and serves it from disk afterwards.

    <root>/enc-<encoder identity>/<image sha256>[.cap<N>].span

- One file per image. The file is written under a temporary name, synced and renamed, so a file that
  exists is complete. A file that fails its length or checksum test is deleted and the image is
  encoded again.
- Bounded: over `max_bytes` the least recently used files are deleted. There is no time limit.
- One directory per encoder identity (the caller's digest of everything that decides the rows). The
  directories of other identities are deleted at start: their spans can never be served again.
- It keeps no memory: files are read and written with the page cache dropped behind them. (On a DGX
  Spark the GPU shares the host's memory and its allocations do not reclaim page cache.)
- It never fails a request: on any I/O error the image is simply encoded as without the cache.

One process owns a directory. The caller serialises the calls (the sidecar's encoder lock).
"""

import json
import os
import shutil
import struct
import zlib
from collections import OrderedDict

MAGIC = b"DSVSPAN1"
SUFFIX = ".span"
DIR_PREFIX = "enc-"


def _advise(fd, advice):
    """posix_fadvise for the whole file, where the platform has it."""
    try:
        os.posix_fadvise(fd, 0, 0, getattr(os, advice))
    except (AttributeError, OSError):
        pass


def _drop_pages(fd):
    """Ask the kernel not to keep this file's pages: the cache must not grow the host's memory use."""
    _advise(fd, "POSIX_FADV_DONTNEED")


class DiskCache:
    def __init__(self, root, max_bytes, identity, log=print):
        self.max_bytes = max_bytes
        self.log = log
        self.dir = os.path.join(root, DIR_PREFIX + identity)
        self.files = OrderedDict()  # file name -> size in bytes, least recently used first
        self.bytes = 0
        os.makedirs(self.dir, exist_ok=True)
        for name in os.listdir(root):
            if name.startswith(DIR_PREFIX) and name != DIR_PREFIX + identity:
                shutil.rmtree(os.path.join(root, name), ignore_errors=True)
        found = []
        for entry in os.scandir(self.dir):
            if entry.name.endswith(SUFFIX):
                st = entry.stat()
                found.append((st.st_mtime_ns, entry.name, st.st_size))
            else:  # an unfinished write of an earlier run
                self._unlink(entry.name)
        for _, name, size in sorted(found):
            self.files[name] = size
            self.bytes += size
        self._make_room(0)

    def get(self, name):
        """(rows, grid, payload) of a stored span, or None."""
        name += SUFFIX
        if name not in self.files:
            return None
        path = os.path.join(self.dir, name)
        try:
            with open(path, "rb") as f:
                _advise(f.fileno(), "POSIX_FADV_SEQUENTIAL")  # larger read-ahead: 4 instead of 8 ms for 10 MiB
                magic, n = struct.unpack("<8sI", f.read(12))
                meta = json.loads(f.read(n))
                payload = f.read()
                _drop_pages(f.fileno())
            if magic != MAGIC or len(payload) != meta["bytes"] or zlib.crc32(payload) != meta["crc32"]:
                raise ValueError("length or checksum mismatch")
            rows, grid = int(meta["rows"]), [int(x) for x in meta["grid"]]
            os.utime(path)  # the order of use survives a restart
        except (OSError, ValueError, KeyError, TypeError, struct.error) as e:
            self.log(f"disk cache: dropped {name}: {e!r}")
            self._forget(name)
            return None
        self.files.move_to_end(name)
        return rows, grid, payload

    def put(self, name, rows, grid, payload):
        """Store a span. Returns True when it is on disk."""
        name += SUFFIX
        meta = json.dumps({"rows": int(rows), "grid": [int(x) for x in grid], "bytes": len(payload),
                           "crc32": zlib.crc32(payload)}).encode()
        size = 12 + len(meta) + len(payload)
        if size > self.max_bytes:
            return False
        self._forget(name)
        evicted = self._make_room(size)
        if evicted:  # one line per stored image when the cache is too small for the images in use
            self.log(f"disk cache: full at {self.max_bytes / 2**30:.2f} GiB, removed the {evicted} least recently used")
        path = os.path.join(self.dir, name)
        try:
            os.makedirs(self.dir, exist_ok=True)  # also after someone emptied the cache by hand
            with open(path + ".tmp", "wb") as f:
                f.write(struct.pack("<8sI", MAGIC, len(meta)))
                f.write(meta)
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
                _drop_pages(f.fileno())
            os.replace(path + ".tmp", path)
        except OSError as e:
            self.log(f"disk cache: could not store {name}: {e!r}")
            self._unlink(name + ".tmp")
            return False
        self.files[name] = size
        self.bytes += size
        return True

    def _make_room(self, need):
        evicted = 0
        while self.files and self.bytes + need > self.max_bytes:
            self._forget(next(iter(self.files)))
            evicted += 1
        return evicted

    def _forget(self, name):
        size = self.files.pop(name, None)
        if size is not None:
            self.bytes -= size
            self._unlink(name)

    def _unlink(self, name):
        try:
            os.unlink(os.path.join(self.dir, name))
        except OSError:
            pass
