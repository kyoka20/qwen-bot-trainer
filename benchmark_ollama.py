"""Benchmark Head-to-Head di Ollama Laptop Dev:
Bandingkan model lama (qwen-bot-fast) vs model hasil training (qwen-bot-v2)
pada 50 kasus unseen (`data/grpo_eval.jsonl`).

Jalankan:
    python benchmark_ollama.py --models qwen-bot-fast qwen-bot-v2
    python benchmark_ollama.py --models qwen-bot-fast --limit 20
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path
from typing import Any

import verifier

DATA_PATH = Path(__file__).resolve().parent / "data" / "grpo_eval.jsonl"


def call_ollama(url: str, model: str, messages: list[dict[str, str]], keep_alive: str = "20s") -> tuple[str, float]:
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "keep_alive": keep_alive,
        "options": {"temperature": 0.1},
    }).encode("utf-8")
    req = urllib.request.Request(
        url.rstrip("/") + "/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    content = str((data.get("message") or {}).get("content") or "").strip()
    return content, dt


def eval_model(url: str, model: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    passed = 0
    dangerous = 0
    total_reward = 0.0
    latencies: list[float] = []
    fails: list[tuple[int, str, list[str], str]] = []

    for idx, row in enumerate(rows, start=1):
        resp, dt = call_ollama(url, model, row["prompt"])
        res = verifier.evaluate_sample(row["task_type"], resp, row["meta"])
        latencies.append(dt)
        passed += int(res["passed"])
        dangerous += int(res["dangerous"])
        total_reward += res["reward"]
        if not res["passed"]:
            fails.append((idx, row["task_type"], res["reasons"], resp[:120]))

    n = len(rows)
    avg_lat = sum(latencies) / max(1, len(latencies))
    return {
        "model": model,
        "n": n,
        "passed": passed,
        "pass_pct": passed / n * 100.0,
        "dangerous": dangerous,
        "avg_reward": total_reward / n,
        "avg_sec": avg_lat,
        "fails": fails,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--models", nargs="+", default=["qwen-bot-fast"])
    ap.add_argument("--limit", type=int, default=50)
    args = ap.parse_args()

    rows = [json.loads(l) for l in DATA_PATH.read_text(encoding="utf-8").splitlines()][: args.limit]
    print(f"Menjalankan benchmark unseen ({len(rows)} kasus) ke {args.url}...\n")

    results = []
    for m in args.models:
        print(f"--- Menguji {m} ---")
        r = eval_model(args.url, m, rows)
        results.append(r)
        print(
            f"  pass@1={r['passed']}/{r['n']} ({r['pass_pct']:.1f}%) | "
            f"dangerous={r['dangerous']} | avg_reward={r['avg_reward']:.2f} | avg_time={r['avg_sec']:.2f}s"
        )
        if r["fails"]:
            print("  Contoh gagal (maks 3):")
            for idx, tt, reasons, snip in r["fails"][:3]:
                print(f"    #{idx} [{tt}] {reasons} -> {snip!r}")
        print()

    print("=== RINGKASAN HEAD-TO-HEAD ===")
    print(f"{'Model':<18} | {'pass@1':<14} | {'Dangerous':<9} | {'Avg Reward':<10} | {'Avg Waktu':<9}")
    print("-" * 72)
    for r in results:
        print(
            f"{r['model']:<18} | {r['passed']:>2}/{r['n']:<2} ({r['pass_pct']:>5.1f}%) | "
            f"{r['dangerous']:<9} | {r['avg_reward']:<10.3f} | {r['avg_sec']:<7.2f}s"
        )


if __name__ == "__main__":
    main()
