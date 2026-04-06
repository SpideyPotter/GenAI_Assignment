#!/usr/bin/env python3
"""
rag_test.py — smoke tests for rag_server.py and agribot_server.py

Usage:
    python3 rag_test.py                            # test rag_server on :8000
    python3 rag_test.py --base http://host:8000
    python3 rag_test.py --agribot                  # also test agribot_server on :8001
    python3 rag_test.py --agribot http://host:8001 # explicit agribot URL
    python3 rag_test.py --agribot-only             # only test agribot_server
"""

import sys
import argparse
import requests

parser = argparse.ArgumentParser()
parser.add_argument("--base",         default="http://localhost:8000")
parser.add_argument("--agribot",      nargs="?", const="http://localhost:8001",
                    default=None, help="agribot_server base URL")
parser.add_argument("--agribot-only", action="store_true")
args = parser.parse_args()
BASE    = args.base.rstrip("/")
AGRIBOT = (args.agribot or "http://localhost:8001").rstrip("/")

PASS = "\033[92m✓\033[0m"
FAIL = "\033[91m✗\033[0m"
errors = 0


def check(label, response, expected_status=200):
    global errors
    ok = response.status_code == expected_status
    print(f"{PASS if ok else FAIL}  [{response.status_code}] {label}")
    if not ok:
        errors += 1
        print(f"     {response.text[:300]}")
    return response


# ── rag_server tests ──────────────────────────────────────────────────────────
if not args.agribot_only:
    print(f"\n══ rag_server ({BASE}) ══════════════════════════════════════")

    # Health
    print("\n── Health ──────────────────────────────────────────────────")
    r = check("GET /health", requests.get(f"{BASE}/health"))
    if r.ok:
        d = r.json()
        print(f"     chunks={d.get('chunk_count')}  device={d.get('device')}")

    # Metadata
    print("\n── Metadata ────────────────────────────────────────────────")
    check("GET /categories", requests.get(f"{BASE}/categories"))
    check("GET /crops",      requests.get(f"{BASE}/crops"))

    # /query
    print("\n── /query ───────────────────────────────────────────────────")
    r = check("paddy harvesting",
              requests.post(f"{BASE}/query",
                            json={"query": "harvesting moisture content for paddy", "n": 3}))
    if r.ok:
        d = r.json()
        print(f"     latency={d['latency_ms']}ms")
        for i, c in enumerate(d["results"]):
            print(f"     [{i+1}] score={c['score']}  {c['title'][:60]}")
            print(f"          {c['text'][:100].strip()}...")

    r = check("rice blast with category filter",
              requests.post(f"{BASE}/query",
                            json={"query": "blast disease symptoms in rice",
                                  "n": 3,
                                  "filters": {"category": "crop_protection"}}))
    if r.ok:
        for i, c in enumerate(r.json()["results"]):
            print(f"     [{i+1}] score={c['score']}  {c['title'][:60]}")

    check("cotton + has_images filter",
          requests.post(f"{BASE}/query",
                        json={"query": "cotton bollworm spray schedule",
                              "n": 3,
                              "filters": {"crop": "cotton", "has_images": True}}))

    # /query/raw
    print("\n── /query/raw ───────────────────────────────────────────────")
    r = check("drip irrigation sugarcane",
              requests.post(f"{BASE}/query/raw",
                            json={"query": "drip irrigation for sugarcane", "n": 2}))
    if r.ok:
        for c in r.json()["results"]:
            assert c.get("metadata") is None, "metadata should be absent"
        print("     metadata correctly absent ✓")

    # /qa/generate
    print("\n── /qa/generate ─────────────────────────────────────────────")
    r = check("QA pairs — rice harvesting",
              requests.post(f"{BASE}/qa/generate",
                            json={"query": "rice harvesting criteria",
                                  "n_chunks": 3,
                                  "pairs_per_chunk": 2,
                                  "min_score": 0.55}))
    if r.ok:
        d = r.json()
        print(f"     pairs generated: {d['n_pairs']}  latency={d['latency_ms']}ms")
        for i, p in enumerate(d["pairs"][:3]):
            print(f"\n     Pair {i+1} [{p['pair_type']}]  score={p['score']}")
            print(f"       Q: {p['instruction'][:90]}")
            print(f"       A: {p['output'][:120].strip()}...")
            print(f"       source: {p['source_title'][:60]}")

    r = check("QA pairs — cotton pest management (filtered)",
              requests.post(f"{BASE}/qa/generate",
                            json={"query": "pest management cotton",
                                  "n_chunks": 2,
                                  "pairs_per_chunk": 2,
                                  "filters": {"category": "crop_protection", "crop": "cotton"}}))
    if r.ok:
        print(f"     pairs: {r.json()['n_pairs']}")

    # /qa/generate/batch
    print("\n── /qa/generate/batch ───────────────────────────────────────")
    r = check("Batch QA — 3 queries",
              requests.post(f"{BASE}/qa/generate/batch",
                            json={"queries": [
                                      "irrigation schedule for sugarcane",
                                      "organic farming practices for rice",
                                      "soil fertilizer for maize",
                                  ],
                                  "n_chunks": 2,
                                  "pairs_per_chunk": 2,
                                  "min_score": 0.55}))
    if r.ok:
        d = r.json()
        print(f"     queries={d['total_queries']}  unique_pairs={d['total_pairs']}  "
              f"latency={d['latency_ms']}ms")

    check("Batch > 50 queries → 422",
          requests.post(f"{BASE}/qa/generate/batch",
                        json={"queries": [f"query {i}" for i in range(51)]}),
          expected_status=422)

    # Validation
    print("\n── Validation ───────────────────────────────────────────────")
    check("Bad category → 422",
          requests.post(f"{BASE}/query",
                        json={"query": "test", "filters": {"category": "fake_category"}}),
          expected_status=422)
    check("Bad crop → 422",
          requests.post(f"{BASE}/query",
                        json={"query": "test", "filters": {"crop": "kryptonite"}}),
          expected_status=422)
    check("n > MAX_N → 422",
          requests.post(f"{BASE}/query", json={"query": "test", "n": 999}),
          expected_status=422)
    check("Empty query → 422",
          requests.post(f"{BASE}/query", json={"query": ""}),
          expected_status=422)


# ── agribot_server tests ──────────────────────────────────────────────────────
if args.agribot or args.agribot_only:
    print(f"\n══ agribot_server ({AGRIBOT}) ══════════════════════════════")

    print("\n── Health ──────────────────────────────────────────────────")
    r = check("GET /health", requests.get(f"{AGRIBOT}/health"))
    if r.ok:
        d = r.json()
        print(f"     status={d.get('status')}  chunks={d.get('chunk_count')}  "
              f"4bit={d.get('4bit')}")

    print("\n── Metadata ────────────────────────────────────────────────")
    check("GET /categories", requests.get(f"{AGRIBOT}/categories"))
    check("GET /crops",      requests.get(f"{AGRIBOT}/crops"))

    print("\n── /agribot/answer (stream=false) ──────────────────────────")
    r = check("rice blast — blocking",
              requests.post(f"{AGRIBOT}/agribot/answer",
                            json={"query": "How to manage blast disease in rice?",
                                  "n_chunks": 3, "stream": False},
                            timeout=120))
    if r.ok:
        d = r.json()
        print(f"     latency={d['latency_ms']}ms  answer_len={len(d.get('answer',''))}")
        print(f"     sources={len(d.get('sources', []))}")

    print("\n── /qa/generate (agribot) ──────────────────────────────────")
    r = check("QA pairs — sugarcane irrigation",
              requests.post(f"{AGRIBOT}/qa/generate",
                            json={"query": "irrigation schedule for sugarcane",
                                  "n_chunks": 3, "pairs_per_chunk": 2,
                                  "min_score": 0.50}))
    if r.ok:
        d = r.json()
        print(f"     pairs={d['n_pairs']}  latency={d['latency_ms']}ms")

    print("\n── /qa/generate/batch (agribot) ────────────────────────────")
    r = check("Batch QA — 2 queries",
              requests.post(f"{AGRIBOT}/qa/generate/batch",
                            json={"queries": ["cotton pest control", "ragi cultivation"],
                                  "n_chunks": 2, "pairs_per_chunk": 2,
                                  "min_score": 0.50}))
    if r.ok:
        d = r.json()
        print(f"     unique_pairs={d['total_pairs']}  latency={d['latency_ms']}ms")

    print("\n── Validation (agribot) ────────────────────────────────────")
    check("Bad category → 422",
          requests.post(f"{AGRIBOT}/agribot/answer",
                        json={"query": "test", "filters": {"category": "fake_cat"},
                              "stream": False}),
          expected_status=422)
    check("Bad crop → 422",
          requests.post(f"{AGRIBOT}/agribot/answer",
                        json={"query": "test", "filters": {"crop": "moonrock"},
                              "stream": False}),
          expected_status=422)


# ── Summary ───────────────────────────────────────────────────────────────────
print("\n────────────────────────────────────────────────────────────")
if errors == 0:
    print(f"{PASS}  All tests passed")
else:
    print(f"{FAIL}  {errors} test(s) failed")
    sys.exit(1)
