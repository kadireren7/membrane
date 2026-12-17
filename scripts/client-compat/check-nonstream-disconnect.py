#!/usr/bin/env python3
"""Regression check: a NON-streaming chat request whose client disconnects
must stop decoding (stability audit, 2026-12).

Before the fix, MEMBRANE kept generating a non-streaming request until EOG
or max_tokens after its client went away; only streaming requests were
cancelled. This check:

  1. measures one complete (connected) request with a long-running prompt,
  2. repeats the same request on a raw socket and closes the socket shortly
     after sending it,
  3. polls GET /v1/status and requires the model to leave "generating" well
     before the connected request's own duration.

If the connected baseline is too short to tell the two apart (the model
stopped early), the check reports INCONCLUSIVE and exits 0, never a fake
pass. Standard library only.

Usage: check-nonstream-disconnect.py --port 8642 --model NAME
"""
import argparse
import json
import socket
import sys
import time
import urllib.request

PROMPT = ("Write the numbers from 1 to 2000 in words, one per line, "
          "without stopping or commenting.")


def status(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/status", timeout=5) as r:
        return json.load(r)


def generating(port):
    return any(m.get("state") == "generating" for m in status(port).get("resident_models", []))


def body(model, max_tokens):
    return json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": max_tokens,
    }).encode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8642)
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-tokens", type=int, default=400)
    a = ap.parse_args()

    # 1. connected baseline
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions",
                                 data=body(a.model, a.max_tokens),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as r:
        done = json.load(r)
    baseline = time.monotonic() - t0
    tokens = done.get("usage", {}).get("completion_tokens", 0)
    print(f"baseline: {tokens} tokens in {baseline:.2f}s")
    if baseline < 2.0:
        print("INCONCLUSIVE: baseline generation too short to distinguish "
              "cancellation from normal completion")
        return 0

    # 2. same request, client disconnects after 0.5 s
    payload = body(a.model, a.max_tokens)
    s = socket.create_connection(("127.0.0.1", a.port), timeout=10)
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
              b"Content-Type: application/json\r\n"
              + f"Content-Length: {len(payload)}\r\n\r\n".encode() + payload)
    time.sleep(0.5)
    if not generating(a.port):
        print("INCONCLUSIVE: generation had not started 0.5 s after the request")
        s.close()
        return 0
    s.close()
    t_close = time.monotonic()

    # 3. it must stop well before the baseline duration
    limit = max(1.0, baseline / 3)
    while time.monotonic() - t_close < baseline + 5:
        if not generating(a.port):
            stopped = time.monotonic() - t_close
            print(f"stopped generating {stopped:.2f}s after disconnect "
                  f"(limit {limit:.2f}s, baseline {baseline:.2f}s)")
            if stopped <= limit:
                print("PASS: non-streaming generation cancelled on disconnect")
                return 0
            print("FAIL: generation continued after the client disconnected")
            return 1
        time.sleep(0.05)
    print("FAIL: still generating long after the client disconnected")
    return 1


if __name__ == "__main__":
    sys.exit(main())
