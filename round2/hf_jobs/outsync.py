"""Mirror a local output dir to the mounted bucket: on a timer, on exit and on SIGTERM/SIGINT. Never raises into the caller.

    with OutSync("/tmp/out", "/bucket/out/run1", every_s=60):
        run()

Each changed file is copied to a temp name next to its target and renamed over it; where the mount refuses the rename the file is
copied in place. Failures are logged and counted (`.failures`), never raised.
"""
import contextlib
import os
import shutil
import signal
import sys
import threading
from pathlib import Path


class OutSync:
    def __init__(self, local_dir, remote_dir, every_s=60, log=None):
        self.local, self.remote, self.every_s = Path(local_dir), Path(remote_dir), every_s
        self.log = log or (lambda msg: print(f"[outsync] {msg}", file=sys.stderr, flush=True))
        self.failures, self.copied, self.syncs = 0, 0, 0
        self._seen = {}                      # relative path -> (size, mtime_ns) last copied
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._old_handlers = {}

    def _copy_one(self, src, dst):
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.outsync-{os.getpid()}.tmp")
        shutil.copyfile(src, tmp)
        try:
            os.replace(tmp, dst)
        except FileExistsError:
            pass                              # a concurrent writer already placed it; the next sync re-checks
        except OSError:
            shutil.copyfile(src, dst)         # a mount without rename: copy in place
        finally:
            if tmp.exists():
                with contextlib.suppress(OSError):
                    tmp.unlink()

    def sync_once(self):
        """Copy every new or changed file; returns the number copied. Never raises."""
        n = 0
        with self._lock:
            try:
                if not self.local.is_dir():
                    return 0
                for src in sorted(p for p in self.local.rglob("*") if p.is_file()):
                    rel = src.relative_to(self.local)
                    try:
                        st = src.stat()
                        key = (st.st_size, st.st_mtime_ns)
                        dst = self.remote / rel
                        if self._seen.get(rel) == key and dst.is_file():
                            continue
                        self._copy_one(src, dst)
                        self._seen[rel] = key
                        n += 1
                    except Exception as e:  # one bad file must not stop the others
                        self.failures += 1
                        self.log(f"copy {rel} failed ({type(e).__name__}: {e}); failures={self.failures}")
                self.syncs += 1
                self.copied += n
            except Exception as e:  # the walk itself failed
                self.failures += 1
                self.log(f"sync failed ({type(e).__name__}: {e}); failures={self.failures}")
        return n

    def _loop(self):
        while not self._stop.wait(self.every_s):
            self.sync_once()

    def _on_signal(self, signum, frame):
        self.log(f"signal {signum}: final sync")
        self.stop()
        prev = self._old_handlers.get(signum, signal.SIG_DFL)
        self._restore_handlers()
        if callable(prev):
            prev(signum, frame)
        else:
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)
        raise SystemExit(128 + signum)        # PID 1 ignores a default-handled signal; exit anyway

    def _restore_handlers(self):
        for s, h in self._old_handlers.items():
            with contextlib.suppress(ValueError, OSError):
                signal.signal(s, h)
        self._old_handlers = {}

    def start(self):
        if threading.current_thread() is threading.main_thread():
            for s in (signal.SIGTERM, signal.SIGINT):
                self._old_handlers[s] = signal.getsignal(s)
                signal.signal(s, self._on_signal)
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="outsync", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        """Stop the timer and run the last sync. Never raises."""
        self._stop.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=max(5.0, self.every_s))
        self.sync_once()
        self.log(f"final sync: {self.copied} file copies over {self.syncs} syncs, {self.failures} failure(s)")

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        self.stop()
        self._restore_handlers()
        return False
