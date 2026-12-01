# When Does Competency-Aware Aggregation Help?

**A pre-registered diagnostic study of client weighting in federated interview-answer scoring**

Zain ul Abdin Jadoon, Mohsin Khan, Muhammad Rizwan · FAST-NUCES, Islamabad · [Paper (PDF)](paper/paper.pdf)

In federated learning (FL), several organisations train one shared model without sharing raw data. The standard method, **FedAvg**, weights each organisation (client) by **how much data it has**. If the largest client has badly labelled data, it drags everyone down.

This repository studies **CA-FedAvg (Competency-Aware FedAvg)**. It weights clients by **how well their model update performs** on a small labelled set held by the server. The repository contains the code, data, every result file and the paper. Every number in the paper can be re-checked from these files.

---

## Key results

The task is 3-class scoring of interview answers. There are three clients: **IT (83% of the data)**, HR (3%) and Business (14%). The table shows the scenario where **the IT client has 50% wrong labels**. Accuracy is on the controlled test set, mean ± SD over 10 independent seeds, using the DistilBERT encoder.

| Aggregation rule | Client weight | Accuracy (%) |
|---|---|---:|
| FedAvg | data size `n_k` | 63.38 ± 5.04 |
| CA-FedAvg (original) | `n_k · (α_k β_k)²` | 67.79 ± 3.07 |
| **CA-Q (corrected, pre-registered)** | `α_k²` | **79.52 ± 1.07** |
| Coordinate-wise median | – | 79.51 ± 0.50 |
| FLTrust | server-trust scores | 75.55 ± 1.94 |
| Uniform (control) | `1/K` | 79.65 ± 0.66 |

*Source: `results/followup/` (seeds 52–61); see `results/followup/summary.md`.*

**In short:**
1. **The competency score `α` correctly detects the noisy client.** Its anchor accuracy drops from 0.79 to 0.60.
2. **The original CA-FedAvg helps only a little** (+2.2 to +4.6 points over FedAvg). Two reasons:
   - it keeps the data-size factor `n_k`, so the noisy IT client still holds 75% of the weight;
   - its robustness term `β` stays near 0.98 for every client, so it carries no signal.
3. **Removing `n_k` (CA-Q) gives +16.1 points on DistilBERT and +11.7 on MiniLM over FedAvg,** and it matches the median. This was a pre-registered test on fresh seeds; Holm-corrected p < 0.001.
4. **Honest caveat: equal weighting (Uniform) does almost as well** (−0.13 / +0.35 points). Most of the gain therefore comes from *not trusting data size*. Competency weighting adds clear value mainly when a *small* noisy client would otherwise be over-weighted. For example, with noise on Business, CA-Q8 beats Uniform by +4.0 points.

---

## Repository layout

```
code/
  fedhead_study.py          main experiment script (embed -> run -> summarize); produced the follow-up study
  fedhead_study_v2_core.py  exact script that produced the main study (identical except for the follow-up additions)
data/frozen_protocol_v2/    leak-controlled train / server-anchor / test splits (CSV)
results/
  main_study/               3,740 runs, seeds 42-51  (summary, per-run JSON logs, per-example predictions)
  followup/                 1,600 runs, seeds 52-61  (+ primary_hypotheses.csv)
analysis/
  verify_results.py         recomputes every metric from the saved predictions
  hypothesis_tests.py       pre-registered primary tests (Holm-corrected)
  make_figures.py           regenerates the paper figures
notebooks/run_on_colab.ipynb  one-click reproduction on a free Colab GPU
docs/PREREGISTRATION.md     follow-up hypotheses, written before any follow-up run
paper/                      paper.pdf, LaTeX source, figures
```

---

## Quick start

```bash
git clone https://github.com/zainjadoon07/CAfedavg-study.git && cd CAfedavg-study
pip install -r requirements.txt
```

### 1. Check the reported results (CPU, a few minutes, no GPU needed)

```bash
python analysis/verify_results.py --results results/main_study --suite core     --seed-start 42
python analysis/verify_results.py --results results/followup   --suite followup --seed-start 52
python analysis/hypothesis_tests.py
python analysis/make_figures.py
```

Expected output: `ALL CHECKS PASSED` for both studies, covering 26,900 metric blocks recomputed with 0 mismatches. The hypothesis table should match Table VII of the paper.

### 2. Re-run the experiments (GPU recommended; free Colab T4 works)

Open `notebooks/run_on_colab.ipynb` in Colab, or run:

```bash
# 1) encode every (question, answer) pair once with the frozen encoders
python code/fedhead_study.py embed --data data/frozen_protocol_v2 --out emb --backbones distilbert,minilm

# 2a) main study: 3,740 runs (seeds 42-51)
python code/fedhead_study.py run --data data/frozen_protocol_v2 --emb emb --out my_main --suite core --seeds 10 --seed-start 42
# 2b) pre-registered follow-up: 1,600 runs (seeds 52-61)
python code/fedhead_study.py run --data data/frozen_protocol_v2 --emb emb --out my_followup --suite followup --seeds 10 --seed-start 52

# 3) tables, mean +/- SD, paired tests
python code/fedhead_study.py summarize --out my_followup
```

- **Resuming:** runs resume automatically if interrupted.
- **Speed test:** `--suite quick --seeds 2` gives a few-minute check that everything works.
- **Runtime:** the follow-up logged about 4.7 GPU-hours of training on a Colab T4.
- **Code version:** each result records the SHA-256 hash of the script that produced it. The main study used `code/fedhead_study_v2_core.py`; the follow-up used `code/fedhead_study.py`.

---

## Method

In each communication round, every client trains locally for one epoch and sends back its model. The server then scores each returned model:

- `α_k` is the accuracy on the server's labelled **anchor set** (6,000 examples).
- `β_k = clip(1 − |α_k − α̃_k| / α_k, 0, 1)` is the accuracy retained on a perturbed copy of the anchor set (casing and whitespace changes).
- **CA-FedAvg:** `S_k = n_k · (α_k β_k)^p`, with `φ_k = S_k / Σ S_j`, and the new global model is `w = Σ φ_k w_k`.
- **CA-Q (corrected):** `S_k = α_k^p`, with no data-size factor and no `β`.

The code is at `code/fedhead_study.py`: `retention()` and the competency block inside `run_job()`.

## Experimental setup

| | |
|---|---|
| Data | 41,280 training examples (IT 34,400 / HR 1,160 / Business 5,720); question families are kept disjoint across splits |
| Test sets | controlled 2,400 · out-of-distribution 2,100 · length-matched 462 (domain-balanced) |
| Clients | **domain3**: 3 natural domain clients · **split8**: IT split into 6 clients, giving 8 |
| Label noise | symmetric or shift noise on chosen clients at 10/30/50%; exact counts |
| Model | frozen DistilBERT-base-uncased or all-MiniLM-L6-v2 (mean pooling) + 2-layer MLP head (256 hidden) |
| Training | 10 rounds, 1 local epoch, batch 256, AdamW (lr 1e-3, weight decay 0.01), full participation |
| Baselines | FedAvg, FedProx (μ = 0.01, 1), coordinate-wise median, trimmed mean, Multi-Krum, FLTrust, Uniform, plus centralised / local-only / server-only references |
| Fairness | the same initialisation and data order per seed for every method; no per-method tuning |
| Statistics | 10 independently trained seeds; paired t-test, Wilcoxon, 95% CI, Holm correction |
| Framework | plain PyTorch (simulated FL) |

## Data

- Labels are **programmatic proxies**, not human ratings:
  - *Excellent* = a full reference answer;
  - *Average* = a partial answer;
  - *Poor* = an off-topic, scrambled or keyword-stuffed answer.
- The question/answer text comes from a cleaned collection of public interview Q&A datasets.
- Domains were assigned by keyword rules.
- Please check the licences of the original public sources before reusing the text commercially.

## Limitations

- **Synthetic labels:** the proxy labels are not human judgements of answer quality.
- **Frozen encoders:** only a classification head is trained. A single-seed full fine-tuning pilot is reported in the paper.
- **Small scale:** one corpus, three domains, at most eight clients, synthetic noise and no adversarial clients.
- **Weak out-of-distribution performance:** OOD and length-matched accuracy stay low (about 42–56% and 35–49%), which shows reliance on surface cues.
- **Earlier results superseded:** an earlier, preliminary evaluation of this project was found to leak test questions into training. It is superseded by this study, as described in the paper.

## Citation

```bibtex
@misc{jadoon2026cafedavg,
  author = {Zain ul Abdin Jadoon and Mohsin Khan and Muhammad Rizwan},
  title  = {When Does Competency-Aware Aggregation Help? A Pre-Registered Diagnostic Study of Client Weighting in Federated Interview-Answer Scoring},
  year   = {2026},
  note   = {Preprint}
}
```

## Acknowledgements

This study grew out of the *FedInterviewAI* final-year project at FAST-NUCES, Islamabad. Experiments ran on Google Colab.

## Licence

The code is released under the MIT Licence (see `LICENSE`). For the text in `data/`, see the **Data** section above.
