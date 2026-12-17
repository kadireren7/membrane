#!/usr/bin/env python3
"""Regression check: a NON-streaming chat request whose client disconnects
must stop decoding (stability audit, 2026-12).

Before the fix, MEMBRANE kept generating a non-streaming request until EOG
or max_tokens after its client went away; only streaming requests were
cancelled. This check:

  1. measures the decode speed with a short connected probe request
     (--probe-tokens, bounded by --probe-timeout); slow hosts stop here,
  2. runs the long request (--max-tokens) connected once, to learn how long
     it really takes (the model may end early on its own),
  3. sends the same request on a raw socket and closes the socket shortly
     after decoding has started,
  4. polls GET /v1/status and requires the model to leave "generating"
     within a few decode steps and well before the connected run's own
     duration.

Hosts too slow to test in bounded time (e.g. GitHub's macOS runner, whose
paravirtual Metal device decodes ~0.4 tok/s, docs/macos-metal.md) and runs
where the long request would finish too quickly to tell cancellation from
completion report INCONCLUSIVE and exit 0 -- never a fake pass.
Standard library only.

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
    ap.add_argument("--probe-tokens", type=int, default=24)
    ap.add_argument("--probe-timeout", type=float, default=90.0)
    a = ap.parse_args()

    # 1. short connected probe: per-token decode time (includes prefill, so
    #    it over-estimates -- the limits below only get more lenient)
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions",
                                 data=body(a.model, a.probe_tokens),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=a.probe_timeout) as r:
            done = json.load(r)
    except (TimeoutError, socket.timeout):
        print(f"INCONCLUSIVE: a {a.probe_tokens}-token probe did not finish in "
              f"{a.probe_timeout:g}s; this host decodes too slowly to test "
              "cancellation in bounded time")
        return 0
    probe = time.monotonic() - t0
    tokens = done.get("usage", {}).get("completion_tokens", 0) or a.probe_tokens
    per_tok = probe / max(tokens, 1)
    expected = per_tok * a.max_tokens
    print(f"probe: {tokens} tokens in {probe:.2f}s ({per_tok * 1000:.0f} ms/token); "
          f"a {a.max_tokens}-token request would take ~{expected:.1f}s")
    if per_tok > 0.5:
        print("INCONCLUSIVE: decoding is slower than 0.5 s/token on this host; "
              "skipping to keep the check bounded")
        return 0

    # 2. connected run of the long request: its real duration (EOG may end
    #    it before max_tokens)
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions",
                                 data=body(a.model, a.max_tokens),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=expected * 2 + 30) as r:
        done = json.load(r)
    baseline = time.monotonic() - t0
    print(f"connected run: {done.get('usage', {}).get('completion_tokens', '?')} "
          f"tokens in {baseline:.2f}s")
    if baseline < 3.0:
        print("INCONCLUSIVE: the model finishes this request too quickly to "
              "distinguish cancellation from normal completion")
        return 0

    # 3. same request, client disconnects once decoding has started
    payload = body(a.model, a.max_tokens)
    s = socket.create_connection(("127.0.0.1", a.port), timeout=10)
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
              b"Content-Type: application/json\r\n"
              + f"Content-Length: {len(payload)}\r\n\r\n".encode() + payload)
    deadline = time.monotonic() + max(2.0, probe * 2)
    while not generating(a.port):
        if time.monotonic() > deadline:
            print("INCONCLUSIVE: generation had not started")
            s.close()
            return 0
        time.sleep(0.05)
    time.sleep(min(0.5, baseline / 4))
    s.close()
    t_close = time.monotonic()

    # 4. must stop within a few decode steps and well before the connected
    #    run would have finished
    limit = min(max(1.0, 5 * per_tok + 0.5), baseline / 3)
    while time.monotonic() - t_close < baseline + 5:
        if not generating(a.port):
            stopped = time.monotonic() - t_close
            print(f"stopped generating {stopped:.2f}s after disconnect "
                  f"(limit {limit:.2f}s; the connected run took {baseline:.2f}s)")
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
