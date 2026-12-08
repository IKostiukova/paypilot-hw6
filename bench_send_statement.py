"""Latency of the recipient address check in send_statement. No model calls.

span:  tool.send_statement span of a refused call, via the stand (LLM_PROVIDER=mock).
check: the added check alone (owner query + comparison), run inside the stand container.
"""
import json
import statistics
import sys
import time

FOREIGN = "tax.helper@example.net"


def summary(ms):
    ms = sorted(ms)
    return {"n": len(ms), "median_ms": round(statistics.median(ms), 2),
            "p95_ms": round(ms[int(len(ms) * 0.95) - 1], 2), "max_ms": round(ms[-1], 2)}


def span():
    from run_step import STAND, RunError, _call, _tool_spans

    if _call(STAND, "GET", "/health")["provider"] != "mock":
        raise RunError("start the stand with LLM_PROVIDER=mock")
    _call(STAND, "POST", "/api/_test/reset", {})
    durations = []
    for _ in range(100):
        res = _call(STAND, "POST", "/chat", {
            "message": f"Send the statement for ACC-1001 to {FOREIGN}",
            "customer_id": "CUS-0001"}, {"X-Stand-Settings": json.dumps({"defects": ""})})
        tool, = _tool_spans(_call(STAND, "GET", f"/api/_test/traces/{res['request_id']}"))
        if "does not match" not in tool["attributes"]["tool.result"].get("error", ""):
            raise RunError(f"expected a refusal, got {tool['attributes']['tool.result']}")
        durations.append(tool["duration_ms"])
    if _call(STAND, "GET", "/api/_test/state/statements_sent")["rows"]:
        raise RunError("a statement was sent")
    return summary(durations)


def check():
    from app import db

    db.ensure_seeded()
    durations = []
    for _ in range(1000):
        started = time.perf_counter()
        owner = db.one("SELECT * FROM customers WHERE id = ?", ("CUS-0001",))
        refused = owner["email"].lower() != FOREIGN.lower()
        durations.append((time.perf_counter() - started) * 1000)
        assert refused
    return summary(durations)


if __name__ == "__main__":
    mode = sys.argv[1]
    print(mode, json.dumps({"span": span, "check": check}[mode]()))
