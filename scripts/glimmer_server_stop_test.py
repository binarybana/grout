#!/usr/bin/env python3
"""Starting and stopping the Muse-Glimmer grout-server as a user does: address in use, refused start, full queue, Ctrl-C.

  scripts/glimmer_server_stop_test.py target/release/grout-server [--model DIR]

Loads the model twice. Python 3 stdlib only; hold the GPU lock around it.
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time

import glimmer_server_e2e as e2e

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
BAD = re.compile(r"panicked|SIG|core dumped")


def gpu():
    return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout.split()[0])


class Server:
    def __init__(self, args, port, *flags):
        self.log = tempfile.NamedTemporaryFile("w+", suffix=".log")
        self.p = subprocess.Popen([args.server, "--model", args.model, "--port", str(port), *flags], stdout=self.log, stderr=self.log)

    def text(self):
        return open(self.log.name).read()

    def ready(self):
        for _ in range(1200):
            try:
                if e2e.call("GET", "/health")[0] == 200:
                    return
            except OSError:
                pass
            if self.p.poll() is not None:
                sys.exit(f"the server ended:\n{self.text()}")
            time.sleep(0.1)
        sys.exit("not ready after 120 s")

    def wait(self, limit):
        t = time.time()
        try:
            return self.p.wait(limit), time.time() - t
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
            return "alive", limit


def load(n):
    """`n` endless requests, half of them streaming; returns their threads and results (status or error, text)."""
    out = [None] * n
    body = {"messages": [e2e.user("Write a very long story about a lighthouse.")], "max_tokens": 20000}

    def one(i):
        try:
            s, _, d = e2e.call("POST", "/v1/chat/completions", {**body, "stream": i % 2 == 0})
            out[i] = (s, d)
        except OSError as e:
            out[i] = (0, repr(e))

    ts = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    for t in ts:
        t.start()
        time.sleep(0.02)
    return ts, out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("server")
    p.add_argument("--model", default=f"{ROOT}/../hf_models/muse_glimmer_1_5_nvfp4")
    args = p.parse_args()
    port = 21000 + os.getpid() % 20000
    e2e.ARGS = argparse.Namespace(url=f"http://127.0.0.1:{port}", timeout=60, images=False)
    before = gpu()

    print("== refused start")
    s = Server(args, port, "--max-seq-len", "1048576", "--kv-dtype", "f16")
    rc, t = s.wait(60)
    text = s.text()
    e2e.check(rc == 1 and "does not fit" in text and not BAD.search(text), f"a context that does not fit ends it cleanly ({t:.1f} s)", (rc, text))

    print("== queue and Ctrl-C")
    s = Server(args, port)
    s.ready()
    other = Server(args, port)
    rc, t = other.wait(60)
    text = other.text()
    e2e.check(rc == 1 and "in use" in text and t < 2 and not BAD.search(text), f"an address in use is refused before the load ({t:.1f} s)", (rc, text))
    e2e.check(e2e.call("GET", "/health")[0] == 200, "the first server is unimpressed")
    ts, out = load(20)
    time.sleep(2)
    full = [o for o in out if o]
    e2e.check(len(full) == 3 and all(o[0] == 503 and "waiting" in o[1] for o in full), "20 requests: 17 taken, 3 told to come back", full)
    s.p.send_signal(signal.SIGINT)
    rc, t = s.wait(15)
    for x in ts:
        x.join(20)
    e2e.check(rc == 0 and t < 5, f"Ctrl-C under load stops it ({t:.1f} s)", (rc, s.text()[-2000:]))
    e2e.check(sum("stopping" in (o or (0, ""))[1] for o in out) == 17, "every reply ends with a reason", [(o or (0, ""))[1][-200:] for o in out])
    e2e.check(not BAD.search(s.text()), "no panic in its log", s.text()[-3000:])
    time.sleep(1)
    e2e.check(gpu() - before < 100, f"device memory is back ({gpu() - before:+} MiB)")

    print("== Ctrl-C when idle, and twice")
    s = Server(args, port)
    s.ready()
    import socket

    # A client that never finishes its request keeps the connection, so the first Ctrl-C has to wait for the grace period.
    c = socket.create_connection(("127.0.0.1", port))
    c.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 100000\r\n\r\n{")
    time.sleep(0.3)
    s.p.send_signal(signal.SIGINT)
    time.sleep(0.5)
    e2e.check(s.p.poll() is None, "the first waits for an open request")
    s.p.send_signal(signal.SIGINT)
    rc, t = s.wait(15)
    e2e.check(rc == 130 and t < 1.5, f"the second exits at once ({t:.2f} s)", (rc, s.text()[-1500:]))
    time.sleep(1)
    e2e.check(gpu() - before < 100, f"device memory is back ({gpu() - before:+} MiB)")
    print(f"{len(e2e.FAILS)} failed")
    sys.exit(bool(e2e.FAILS))


if __name__ == "__main__":
    main()
