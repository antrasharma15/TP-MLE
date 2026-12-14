"""Presentation demo: runs the 3 TP-MLE stories against a running API and prints results.

Start the API first (real models: do NOT set TP_MLE_MOCK_MODELS), then:
    python -m evaluation.live_demo                 # http://127.0.0.1:8000
    python -m evaluation.live_demo --url http://127.0.0.1:8000
Use a fresh DB for a clean demo (e.g. SQLITE_DB_PATH=data/sqlite/demo.db, delete it first).
"""

from __future__ import annotations

import argparse
import json
import urllib.request

URL = "http://127.0.0.1:8000"


def call(method: str, path: str, body: dict | None = None):
    req = urllib.request.Request(
        URL + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"content-type": "application/json"},
        method=method,
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read())


def context(query: str, task_domain: str, when: str) -> dict:
    return call("POST", "/context", {"query": query, "task_domain": task_domain, "current_time": when})


def show_context(res: dict) -> None:
    b, r = res["built_context"], res["retrieval_result"]
    print("   -> given to AI      :", [e["fact"] for e in b["included_confirmed"]])
    print("   -> ask user first   :", [e["fact"] for e in b["included_unverified"]])
    print("   -> blocked          :", [x["memory"]["fact"] for x in r["blocked_memories"]])


def memories() -> None:
    for m in call("GET", "/memories"):
        print(f"   {m['status'].upper():<11} belief={m['confidence']:.2f}  {m['fact']}")


def main() -> None:
    global URL
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=URL)
    URL = ap.parse_args().url.rstrip("/")

    print("\n=== DEMO 1: stale memory (React -> Angular) ===")
    call("POST", "/memories/ingest", {"text": "Our app uses React.", "timestamp": "2026-01-10T10:00:00Z"})
    print(" Jan: 'Our app uses React.'")
    call("POST", "/memories/ingest", {"text": "We moved to Angular.", "timestamp": "2026-03-05T10:00:00Z"})
    print(" Mar: 'We moved to Angular.'")
    memories()
    print(" Apr: 'Write a frontend component for login.'")
    show_context(context("Write a frontend component for login.", "engineering", "2026-04-01T10:00:00Z"))

    conflicts = call("GET", "/conflicts")
    if conflicts:
        ang = next(m["memory_id"] for m in call("GET", "/memories") if "Angular" in m["fact"])
        call("POST", f"/conflicts/{conflicts[0]['conflict_id']}/resolve",
             {"winning_memory_id": ang, "at": "2026-04-01T10:05:00Z"})
        print(" User confirms: 'Yes, we use Angular now.'")
        memories()
        show_context(context("Write a frontend component for login.", "engineering", "2026-04-01T10:10:00Z"))

    print("\n=== DEMO 2: task leakage (Python preference, Kotlin task) ===")
    call("POST", "/memories/ingest", {"text": "I prefer Python.", "timestamp": "2026-04-01T11:00:00Z"})
    print(" 'I prefer Python.'  then: 'Write Kotlin code for an Android login screen.'")
    show_context(context("Write Kotlin code for an Android login screen.", "android", "2026-04-01T11:05:00Z"))

    print("\n=== DEMO 3: learning from corrections ===")
    before = call("GET", "/learning")["source_trust"]
    for i in range(3):
        res = call("POST", "/memories/ingest", {"text": f"Our team uses Jira {i}.", "timestamp": "2026-04-02T10:00:00Z"})
        mid = res["outcomes"][0]["new_memory"]["memory_id"]
        call("POST", f"/memories/{mid}/refute", {"at": "2026-04-03T10:00:00Z"})
    after = call("GET", "/learning")["source_trust"]
    print(f" user trust before: {before['user']:.3f}  after 3 wrong facts: {after['user']:.3f}")
    print("\nOpen the dashboard (streamlit run dashboard/app.py) to show the same data visually.")


if __name__ == "__main__":
    main()
