"""Resume the study after transient failures, retaining completed outcomes."""
import argparse
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


def log(message):
    print(f"[{datetime.now().isoformat(timespec='seconds')}] {message}", flush=True)


def progress(folder):
    total = 0
    for name in ("train_outcomes.jsonl", "dev_outcomes.jsonl"):
        path = folder / name
        if path.exists():
            with path.open(encoding="utf-8") as f:
                total += sum(1 for line in f if line.strip())
    return total


def stop(signum, frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/policy_study"))
    parser.add_argument("--max-stalled-restarts", type=int, default=10)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, stop)
    stalled = 0
    child = None
    try:
        while True:
            before = progress(args.output)
            log(f"Starting/resuming study with {before} saved outcomes")
            child = subprocess.Popen([sys.executable, "-m", "rag_bandit.run_study",
                                      "--output", str(args.output)], start_new_session=True)
            code = child.wait()
            child = None
            if code == 0:
                log("Study and tuning completed")
                return
            after = progress(args.output)
            stalled = 0 if after > before else stalled + 1
            if stalled >= args.max_stalled_restarts:
                log(f"Stopped after {stalled} attempts without progress. Inspect the preceding error.")
                raise SystemExit(code or 1)
            delay = min(30 * (2 ** max(stalled - 1, 0)), 300)
            log(f"Study exited {code}; {after} outcomes saved. Retrying in {delay}s")
            time.sleep(delay)
    except KeyboardInterrupt:
        log("Stopping supervisor")
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        raise SystemExit(130)


if __name__ == "__main__":
    main()
