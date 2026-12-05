"""Test 30 questions with two chunk sizes.  Run with:  python evaluate.py
Put your PDFs in the pdfs/ folder first (the app saves uploads there too)."""
import json
import time
from pathlib import Path

import rag


def is_correct(item, answer):
    answer = answer.lower()
    said_idk = answer.startswith("i do not know")
    if not item.get("answerable", True):
        return said_idk                       # correct = it refused
    return (not said_idk) and all(k.lower() in answer for k in item["keywords"])


def ask_with_retry(question, size):
    for _ in range(3):
        try:
            return rag.ask(question, size)
        except Exception as e:                # usually the free rate limit
            print(f"   retrying after error: {e}")
            time.sleep(20)
    return {"answer": "ERROR", "sources": []}


pdfs = sorted(Path(rag.PDF_DIR).glob("*.pdf"))
if not pdfs:
    raise SystemExit(f"No PDFs found in {rag.PDF_DIR}/. Add some first.")
questions = json.load(open("eval_questions.json", encoding="utf-8"))

results = {}
for size in rag.CHUNK_SIZES:
    print(f"\n=== Chunk size {size} ===")
    rag.clear(size)
    for pdf in pdfs:
        rag.ingest_pdf(pdf, size)

    correct = page_hits = page_total = 0
    for i, item in enumerate(questions, start=1):
        result = ask_with_retry(item["question"], size)
        ok = is_correct(item, result["answer"])
        correct += ok
        if item.get("answerable", True) and "page" in item:
            page_total += 1
            page_hits += any(s["page"] == item["page"] for s in result["sources"])
        print(f"{i:>2}. {'PASS' if ok else 'FAIL'}  {item['question']}")
        time.sleep(2)                         # stay under the free rate limit

    results[size] = (round(100 * correct / len(questions), 1),
                     round(100 * page_hits / page_total, 1) if page_total else 0)

print("\n=== RESULTS ===")
print(f"{'Chunk size':<12}{'Answer accuracy':<18}{'Correct page cited'}")
for size, (acc, page) in results.items():
    print(f"{size:<12}{str(acc) + '%':<18}{page}%")
