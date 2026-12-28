#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tests for kv_store_cleaner.py, without vLLM, GPU or root: python3 test_kv_store_cleaner.py"""
import argparse
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kv_store_cleaner as C  # noqa: E402

LENGTH = 4096


def write(path, atime, mtime=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"x" * LENGTH)
    os.utime(path, ns=(int(atime * 1e9), int((mtime or atime) * 1e9)))


class CleanerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self.tmp.name, "store")
        os.makedirs(self.dir)
        self.outside = os.path.join(self.tmp.name, "outside.bin")
        write(self.outside, 1)
        self.left = 100.0
        self.original = C.is_own_tmpfs, C.usage, C.memory_left
        self.collected = 0
        self.collect = C.collect
        C.is_own_tmpfs = lambda o: True
        C.usage = lambda o: (10 * LENGTH, sum(d[1] for d in self.collect(o)))
        C.memory_left = lambda: self.left

        def count(o):
            self.collected += 1
            return self.collect(o)
        C.collect = count

    def tearDown(self):
        C.is_own_tmpfs, C.usage, C.memory_left = self.original
        C.collect = self.collect
        self.tmp.cleanup()

    def go(self, thorough=False, **kw):
        return C.sweep(argparse.Namespace(**{**dict(dir=self.dir, high=0.85, low=0.75, reserve=16, tmp_age=600), **kw}),
                       thorough, int(5000e9))

    def blocks(self, n):
        paths = [os.path.join(self.dir, "weights", "model_abc_r0", f"{i:03x}", f"{i:02x}_g0", f"h{i:04d}.bin")
                 for i in range(n)]
        for i, p in enumerate(paths):
            write(p, 1000 + i)
        return paths

    def test_enough_room(self):
        self.blocks(8)
        self.assertEqual(self.go()["deleted"], 0)
        self.assertEqual(self.collected, 0)  # does not even walk through the files

    def test_full_oldest_first(self):
        paths = self.blocks(10)
        cfg = os.path.join(self.dir, "weights", "model_abc", "config.json")
        write(cfg, 1)
        b = self.go()
        self.assertEqual(b["deleted"], 3)
        self.assertEqual([os.path.exists(p) for p in paths], [False] * 3 + [True] * 7)
        self.assertTrue(os.path.exists(cfg))

    def test_recently_read_stays(self):
        paths = self.blocks(10)
        os.utime(paths[0], ns=(int(4000e9), int(1000e9)))
        self.go()
        self.assertTrue(os.path.exists(paths[0]))
        self.assertFalse(os.path.exists(paths[1]))

    def test_half_written_only_when_old(self):
        young, old = (os.path.join(self.dir, "a", n) for n in ("x.bin_1.tmp", "y.bin_2.tmp"))
        write(young, 4990)
        write(old, 1000)
        self.go()
        self.assertTrue(os.path.exists(old))
        b = self.go(True)
        self.assertTrue(os.path.exists(young))
        self.assertFalse(os.path.exists(old))
        self.assertEqual(b["deleted"], 1)

    def test_machine_needs_memory(self):
        self.blocks(5)
        self.left = 15.9
        b = self.go()
        self.assertEqual(b["deleted"], 5)
        self.assertIn("left", b["reason"])

    def test_never_follows_links(self):
        self.blocks(10)
        os.symlink(self.outside, os.path.join(self.dir, "trap.bin"))
        foreign = os.path.join(self.tmp.name, "foreign")
        write(os.path.join(foreign, "important.bin"), 1)
        os.symlink(foreign, os.path.join(self.dir, "folder-trap"))
        self.left = 0.1
        self.go(True)
        self.assertTrue(os.path.exists(self.outside))
        self.assertTrue(os.path.exists(os.path.join(foreign, "important.bin")))
        self.assertTrue(os.path.islink(os.path.join(self.dir, "trap.bin")))

    def test_nothing_without_a_drive(self):
        self.blocks(10)
        C.is_own_tmpfs = lambda o: False
        self.assertEqual(self.go(True), {"store": "not mounted"})
        self.assertEqual(len(self.collect(self.dir)), 10)

    def test_empty_folders(self):
        self.blocks(2)
        os.makedirs(os.path.join(self.dir, "empty1", "empty2"))
        self.assertGreaterEqual(self.go(True)["empty_folders_removed"], 2)
        self.assertEqual(len(self.collect(self.dir)), 2)
        self.assertTrue(os.path.isdir(self.dir))

    def test_recognises_a_real_drive(self):
        self.assertFalse(self.original[0](self.dir))
        self.assertFalse(self.original[0]("/proc"))  # mounted, but not a RAM drive
        if os.path.ismount("/dev/shm"):
            self.assertTrue(self.original[0]("/dev/shm"))


if __name__ == "__main__":
    unittest.main()
