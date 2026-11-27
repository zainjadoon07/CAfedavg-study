"""Independently verify a results folder produced by code/fedhead_study.py.

Checks:
  1. every expected run is present exactly once;
  2. every run records the same code SHA-256 as study_config.json;
  3. every accuracy / macro-F1 / confusion matrix recomputes exactly from the
     saved per-example predictions (preds.zip) and the test-set labels;
  4. every noisy run corrupted exactly round(rate * n_k) labels.

Usage:
  python analysis/verify_results.py --results results/main_study --suite core     --seed-start 42
  python analysis/verify_results.py --results results/followup   --suite followup --seed-start 52
"""
import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import fedhead_study as fs  # noqa: E402  (metrics(), job ids and suite definitions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--data", default=str(ROOT / "data" / "frozen_protocol_v2"))
    ap.add_argument("--suite", required=True, choices=["core", "followup"])
    ap.add_argument("--seed-start", type=int, required=True)
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    R = Path(a.results)

    rows = [json.loads(l) for l in (R / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ids = [r["job_id"] for r in rows]
    seeds = list(range(a.seed_start, a.seed_start + a.seeds))
    expected = {fs.job_id(j) for j in fs.build_jobs(a.suite, ["distilbert", "minilm"], seeds)}
    ok = True

    def report(name, passed, detail):
        nonlocal ok
        ok &= passed
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")

    report("runs", len(ids) == len(set(ids)) and set(ids) == expected,
           f"{len(ids)} runs, {len(set(ids))} unique, {len(expected - set(ids))} missing, {len(set(ids) - expected)} unexpected")

    sha = json.loads((R / "study_config.json").read_text())["code_sha256"]
    report("code hash", all(r.get("code_sha256") == sha for r in rows), f"all runs carry {sha[:12]}...")

    labels = {es: pd.read_csv(Path(a.data) / f"{es}.csv")["label"].values for es in fs.EVAL_SETS}
    checked = mism = 0
    with zipfile.ZipFile(R / "preds.zip") as zf:
        for r in rows:
            z = np.load(io.BytesIO(zf.read(f"preds/{r['pred_file']}")), allow_pickle=False)
            for g, ev in r["eval"].items():
                for es, m in ev.items():
                    mm = fs.metrics(labels[es], z[f"{g}__{es}"].astype(int))
                    checked += 1
                    if abs(mm["acc"] - m["acc"]) > 1e-12 or abs(mm["macro_f1"] - m["macro_f1"]) > 1e-12 or mm["cm"] != m["cm"]:
                        mism += 1
    report("metrics recompute from predictions", mism == 0, f"{checked} metric blocks, {mism} mismatches")

    noisy = [r for r in rows if r["noise"]]
    exact = sum(sum(int(round(r["noise"]["rate"] * r["clients"][c])) for c in r["noise"]["targets"]) == r["n_noisy"] for r in noisy)
    report("exact noise counts", exact == len(noisy), f"{exact} of {len(noisy)} noisy runs")

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
