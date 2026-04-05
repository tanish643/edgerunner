# test_system.py - End-to-end integration tests

import sys
import time
import json
import requests

API = "http://127.0.0.1:8000"


def test_query(name, query, expected_route, timeout=600):
    print(f"\n{'='*60}")
    print(f"TEST: {name}")
    print(f"QUERY: {query}")
    print(f"EXPECTED ROUTE: {expected_route}")
    print(f"{'='*60}")

    start = time.time()
    try:
        res = requests.post(f"{API}/query", json={"query": query}, timeout=timeout)
        elapsed = time.time() - start
        data = res.json()

        route = data.get("route", "?")
        status = data.get("status", "?")
        sources = data.get("sources", [])
        suggestions = data.get("suggestions", [])
        answer = data.get("answer", "")

        print(f"TIME:   {elapsed:.1f}s")
        print(f"STATUS: {status}")
        print(f"ROUTE:  {route}")
        if sources:
            print(f"SOURCES: {', '.join(sources)}")
        print(f"ANSWER: {answer[:250]}...")
        print(f"SUGGESTIONS: {len(suggestions)}")

        passed = status == "ok" and route == expected_route and len(answer) > 20
        print(f"\nRESULT: {'PASS' if passed else 'FAIL'}")
        return passed
    except Exception as e:
        print(f"ERROR: {e}")
        print("RESULT: FAIL")
        return False


def test_upload(timeout=600):
    print(f"\n{'='*60}")
    print(f"TEST: File Upload + Ingestion")
    print(f"{'='*60}")

    # Create temp file
    test_content = (
        "Blockchain technology is a decentralized digital ledger that records "
        "transactions across a network of computers. It provides transparency, "
        "security, and immutability. Key applications include cryptocurrency, "
        "supply chain management, and smart contracts."
    )
    with open("documents/blockchain_test.txt", "w") as f:
        f.write(test_content)

    start = time.time()
    try:
        with open("documents/blockchain_test.txt", "rb") as f:
            res = requests.post(f"{API}/upload", files={"file": f}, timeout=timeout)
        elapsed = time.time() - start
        data = res.json()

        print(f"TIME:    {elapsed:.1f}s")
        print(f"STATUS:  {data.get('status')}")
        print(f"FILE:    {data.get('filename')}")
        print(f"CHUNKS:  {data.get('chunks')}")
        print(f"MESSAGE: {data.get('message')}")

        passed = data.get("status") == "ok" and data.get("chunks", 0) > 0
        print(f"\nRESULT: {'PASS' if passed else 'FAIL'}")
        return passed
    except Exception as e:
        print(f"ERROR: {e}")
        print("RESULT: FAIL")
        return False


if __name__ == "__main__":
    print("=" * 60)
    print("  FULL SYSTEM INTEGRATION TEST")
    print("=" * 60)

    # Check server
    try:
        r = requests.get(f"{API}/health", timeout=5)
        print(f"\nServer: OK")
    except Exception:
        print("\nServer not running! Start with: uvicorn app:app")
        sys.exit(1)

    results = []

    # Test 1: Document query (RAG)
    results.append(test_query(
        "Document Query (RAG)",
        "What are the challenges of using AI in healthcare?",
        "document",
    ))

    # Test 2: General query (direct LLM)
    results.append(test_query(
        "General Query (LLM)",
        "What is the capital of Japan?",
        "general",
    ))

    # Test 3: Multi-step query (Agent)
    results.append(test_query(
        "Multi-step Query (Agent)",
        "Summarize the key topics across all my documents",
        "multi_step",
        timeout=1200,
    ))

    # Test 4: File upload
    results.append(test_upload())

    # Summary
    print(f"\n{'='*60}")
    print(f"  SUMMARY: {sum(results)}/{len(results)} tests passed")
    print(f"{'='*60}")

    labels = ["Document RAG", "General LLM", "Multi-step Agent", "File Upload"]
    for label, passed in zip(labels, results):
        print(f"  {'PASS' if passed else 'FAIL'} - {label}")

    sys.exit(0 if all(results) else 1)
