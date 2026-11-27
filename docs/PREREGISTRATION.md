# Follow-up study: pre-registration (written 17 Nov 2026, BEFORE any follow-up run)

## Motivation (post-hoc, from `01_RESULTS_FINDINGS.md`)
The v2 study found three things about CA-FedAvg (`S_k = n_k·(α_k β_k)^p`):
- **β is ~constant**, so it carries no signal (F1).
- **The linear `n_k` factor** keeps a noisy dominant client's weight high: 0.833 → 0.746 at p=2 (F3).
- **Count-free rules (Median) do well** under domain imbalance (F4).

These variants were designed **after** seeing those results. They are therefore evaluated on **fresh seeds (52–61)** that the v2 study never used, and all methods are re-run on those seeds.

## Methods (fixed now, no additions or tuning later)

| Name | Weight `S_k` (normalized to sum 1) | Role |
|---|---|---|
| `fedavg` | n_k | baseline |
| `uniform` | 1 (equal client weights) | **control**: separates "equal weighting" from "quality weighting" |
| `median` | coordinate-wise median | robust baseline |
| `fltrust` | FLTrust (server-root trust) | robust baseline using the same server data |
| `ca_p2` | n_k·(αβ)^2 | original CA-FedAvg |
| `ca_q2` | α^2 | quality-only CA (no n_k, no β) |
| `ca_q8` | α^8 | sharper quality-only CA |
| `ca_d2` | √n_k · α^2 | count-dampened CA |

The p values (2, 8) and γ = 0.5 are fixed here and will not be tuned.

## Conditions
- **Encoders:** DistilBERT and MiniLM, the same frozen embeddings as v2.
- **domain3:** clean, plus HR / IT / Business symmetric noise at 30% and 50% (7 conditions).
- **split8:** clean, `IT1-sym-0.5`, `IT1+IT2+IT3-shift-0.5` (3 conditions).
- **Seeds:** 52–61 (10).
- **Hyperparameters:** identical to v2: 10 rounds, 1 local epoch, batch 256, AdamW lr 1e-3, MLP 256 hidden.

Total: 2 encoders × 10 conditions × 8 methods × 10 seeds = **1,600 runs**.

## Hypotheses and primary analysis
- **Primary metric:** controlled-test accuracy.
- **H1:** `ca_q2` > `fedavg` under **IT-sym-0.5** (both encoders).
- **H2:** `ca_q2` > `uniform` under IT-sym-0.5. This tests whether *quality* weighting adds value beyond equal weighting.
- **H3:** `ca_q2` ≥ `median` and `ca_q2` ≥ `fltrust` under IT-sym-0.5.
- **H4 (no-harm):** `ca_q2` is not worse than `uniform` on clean data.

**Primary test family:** H1, H2, H3 (two comparisons: against Median and against FLTrust) and H4, which is 5 comparisons per encoder × 2 encoders = **10 tests**. Each uses a paired t-test across seeds with Holm correction over those 10 tests (one-sided in the stated direction for H1–H3, two-sided for H4), and we report mean Δ, 95% CI and seed wins/losses.

`ca_q8`, `ca_d2` and all other conditions and metrics (OOD, length-matched) are **secondary/exploratory** and are reported in full without claims of significance.

## Reporting commitment
All 1,600 runs are reported, whatever the outcome. If H1–H3 fail, the paper states so. The v2 study (seeds 42–51) remains the main confirmatory study for the original algorithm.
