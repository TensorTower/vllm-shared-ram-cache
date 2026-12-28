#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Makes room in a RAM drive that several vLLM instances use as a shared KV store.

vLLM's filesystem tier ("fs") writes one file for every block of text it has read and never deletes old ones.
The RAM drive cannot be swapped out, so somebody has to keep it from filling up. This service deletes the files
that have gone unused the longest. It goes by access time, so the drive has to be mounted with strictatime.

  - when the drive is fuller than --high, it makes room down to --low
  - when the machine has less than --reserve GiB of memory left, it frees memory up to --reserve + 4 GiB
  - half-written files (*.tmp) are only deleted after --tmp-age seconds, empty folders along the way

If vLLM misses a file afterwards, it reads that part of the text again (kv_load_failure_policy "recompute").

It only deletes *.bin and *.tmp files, only if --dir itself is a mounted tmpfs, and it never follows a symbolic
link, because the containers can write there. It never looks into a file.

  kv_store_cleaner.py [--dir /run/vllm-kv-store] [--high 0.93] [--low 0.88] [--reserve 16] [--interval 2] [--once]
"""
import argparse
import json
import os
import stat
import sys
import time

GIB = 1 << 30


def log(text):
    print(time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()) + " " + text, flush=True)


def is_own_tmpfs(path):
    try:
        real = os.path.realpath(path)
        with open("/proc/self/mounts", encoding="utf-8") as f:
            return any(field[1] == real and field[2] == "tmpfs" for field in (line.split() for line in f) if len(field) >= 3)
    except OSError:
        return False


def memory_left():
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            return next(int(line.split()[1]) / (1 << 20) for line in f if line.startswith("MemAvailable:"))
    except (OSError, ValueError, StopIteration):
        return None


def usage(path):
    s = os.statvfs(path)
    return s.f_blocks * s.f_frsize, (s.f_blocks - s.f_bavail) * s.f_frsize


def collect(root):
    """All *.bin and *.tmp files: (access time, size, folder, name, half-written, write time). Follows no link."""
    found, stack = [], [""]
    while stack:
        rel = stack.pop()
        try:
            fd = os.open(os.path.join(root, rel) if rel else root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except OSError:
            continue
        try:
            with os.scandir(fd) as it:
                for entry in it:
                    try:
                        s = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if stat.S_ISDIR(s.st_mode):
                        stack.append(os.path.join(rel, entry.name) if rel else entry.name)
                    elif stat.S_ISREG(s.st_mode) and entry.name.endswith((".bin", ".tmp")):
                        found.append((s.st_atime_ns, s.st_blocks * 512, rel, entry.name,
                                      entry.name.endswith(".tmp"), s.st_mtime_ns))
        finally:
            os.close(fd)
    return found


def delete(root, rel, name):
    if "/" in name or name in (".", ".."):
        return False
    try:
        fd = os.open(os.path.join(root, rel) if rel else root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        return False
    try:
        if not stat.S_ISREG(os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode):
            return False
        os.unlink(name, dir_fd=fd)
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def remove_empty_folders(root):
    n = 0
    for folder, _, files in os.walk(root, topdown=False, followlinks=False):
        if folder == root or files or os.path.islink(folder):
            continue
        try:
            os.rmdir(folder)  # fails by itself if something is still inside; vLLM creates the folder again when it needs it
            n += 1
        except OSError:
            pass
    return n


def sweep(opt, thorough=False, now=None):
    """Look once and make room if necessary. thorough: also old half-written files and empty folders."""
    if not is_own_tmpfs(opt.dir):
        return {"store": "not mounted"}
    now = now or time.time_ns()
    size, used = usage(opt.dir)
    left = memory_left()
    target, reasons = used, []
    if used > opt.high * size:
        target = opt.low * size
        reasons.append(f"{used / size:.0%} used")
    if left is not None and left < opt.reserve:
        target = min(target, max(0, used - (opt.reserve + 4 - left) * GIB))
        reasons.append(f"only {left:.1f} GiB of memory left")
    result = {"size_gib": round(size / GIB, 1), "used_gib": round(used / GIB, 2),
              "memory_left_gib": None if left is None else round(left, 1), "deleted": 0}
    if not reasons and not thorough:
        return result
    files = collect(opt.dir)
    result["files"] = len(files)
    for _, length, rel, name, partial, mtime in files:
        if partial and now - mtime > opt.tmp_age * 1e9 and delete(opt.dir, rel, name):
            result["deleted"] += 1
            used -= length
    last = None
    for atime, length, rel, name, partial, _ in sorted(d for d in files if not d[4]):
        if used <= target:
            break
        if delete(opt.dir, rel, name):
            result["deleted"] += 1
            used -= length
            last = atime
    if thorough:
        result["empty_folders_removed"] = remove_empty_folders(opt.dir)
    if reasons:
        result["reason"] = ", ".join(reasons)
    if last is not None:
        result["last_used_min_ago"] = round((now - last) / 6e10, 1)  # this is how far back the store reaches
    result["used_gib"] = round(used / GIB, 2)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="/run/vllm-kv-store", help="where the RAM drive is mounted")
    parser.add_argument("--high", type=float, default=0.93, help="make room above this share")
    parser.add_argument("--low", type=float, default=0.88, help="down to this share")
    parser.add_argument("--reserve", type=float, default=16, help="GiB of memory the machine should have left")
    parser.add_argument("--interval", type=float, default=2, help="seconds between two looks at the fill level")
    parser.add_argument("--tmp-age", type=float, default=600, help="delete half-written files only from this age on (s)")
    parser.add_argument("--once", action="store_true", help="look once, clean up if necessary, print the result")
    opt = parser.parse_args(argv)
    if not 0 <= opt.low < opt.high <= 1:
        print("0 <= low < high <= 1 is required", file=sys.stderr)
        return 2
    if opt.once:
        print(json.dumps(sweep(opt, True), ensure_ascii=False))
        return 0
    log(f"cleaner started: {opt.dir}, from {opt.high:.0%} down to {opt.low:.0%}, reserve {opt.reserve:.0f} GiB, every {opt.interval:.0f} s")
    thorough = logged = time.monotonic()
    while True:
        now = time.monotonic()
        due = now - thorough > 300
        if due:
            thorough = now
        try:
            result = sweep(opt, due)
        except Exception as e:  # noqa: BLE001 - the service should keep running
            result = {"error": f"{type(e).__name__}: {e}"[:300]}
        if result.get("reason") or result.get("error") or now - logged > 1800:
            log(json.dumps(result, ensure_ascii=False))
            logged = now
        time.sleep(opt.interval)


if __name__ == "__main__":
    sys.exit(main())
