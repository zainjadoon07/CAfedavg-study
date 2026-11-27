"""Pre-registered primary analysis of the follow-up study (docs/PREREGISTRATION.md).

Ten paired tests over seeds 52-61 on controlled-test accuracy (domain3), Holm-corrected:
  H1  ca_q2 > fedavg   (IT-sym-0.5)            one-sided
  H2  ca_q2 > uniform  (IT-sym-0.5)            one-sided
  H3a ca_q2 >= median  (IT-sym-0.5)            one-sided
  H3b ca_q2 >= fltrust (IT-sym-0.5)            one-sided
  H4  ca_q2 vs uniform (clean)                 two-sided (no-harm check)
for both encoders.

Usage:  python analysis/hypothesis_tests.py [--results results/followup]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
TESTS = [("H1", "IT-sym-0.5", "fedavg", "greater"), ("H2", "IT-sym-0.5", "uniform", "greater"),
         ("H3a", "IT-sym-0.5", "median", "greater"), ("H3b", "IT-sym-0.5", "fltrust", "greater"),
         ("H4", "clean", "uniform", "two-sided")]


def holm(p):
    order, k, adj, run = np.argsort(p), len(p), np.empty(len(p)), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (k - i) * p[j]))
        adj[j] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results" / "followup"))
    a = ap.parse_args()
    df = pd.read_csv(Path(a.results) / "all_runs_flat.csv")
    rows = []
    for bb in ["distilbert", "minilm"]:
        for hyp, cond, base, side in TESTS:
            g = df[(df.backbone == bb) & (df.partition == "domain3") & (df.condition == cond)]
            x = g[g.method == "ca_q2"].set_index("seed").controlled_test_acc
            y = g[g.method == base].set_index("seed").controlled_test_acc.reindex(x.index)
            d = (x - y).values * 100
            h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            rows.append(dict(hyp=hyp, encoder=bb, condition=cond, baseline=base, side=side,
                             diff_pp=d.mean(), ci_low=d.mean() - h, ci_high=d.mean() + h,
                             p_raw=stats.ttest_1samp(d, 0, alternative=side).pvalue,
                             wilcoxon_p=stats.wilcoxon(d, alternative=side).pvalue,
                             wins=int((d > 0).sum()), losses=int((d < 0).sum())))
    P = pd.DataFrame(rows)
    P["holm_p"] = holm(P.p_raw.values)
    P["significant"] = P.holm_p < 0.05
    pd.set_option("display.width", 200)
    print(P.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
