"""FedInterviewAI frozen-encoder federated study (head-only training).

Three commands:
  embed      encode every V2 question/answer pair once with a frozen encoder
  run        run the federated experiment suite on the cached embeddings (resumable)
  summarize  build mean +- SD tables and paired tests from results.jsonl

Reads the frozen V2 protocol data (research_v2/data/frozen_protocol_v2) read-only.
Nothing in the existing FedInterviewAI code base is imported or modified.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

EVAL_SETS = ["anchor_eval", "controlled_test", "ood_test", "length_matched", "dev_validation"]
PERTURB_SEEDS = [42, 43, 44, 45, 46]
LABELS = [0, 1, 2]  # 0 Poor, 1 Average, 2 Excellent
DEFAULT_BACKBONES = {
    "distilbert": "distilbert-base-uncased",
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
}

HP = dict(rounds=10, local_epochs=1, batch=256, lr=1e-3, weight_decay=0.01, hidden=256,
          dropout=0.1, fedprox_mu=0.01, beta_eps=1e-8, krum_f=1, trim_frac=0.2)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def pair_key(q, a):
    return hashlib.sha1((str(q) + "\x1f" + str(a)).encode("utf-8")).hexdigest()


def stable_int(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode()) & 0x7FFFFFFF


# ----------------------------------------------------------------------------- data
def read_split(data, name, limit=None, keep_ids=None):
    df = pd.read_csv(Path(data) / f"{name}.csv", dtype={"question": str, "answer": str})
    df["question"] = df["question"].fillna("")
    df["answer"] = df["answer"].fillna("")
    if keep_ids is not None:
        df = df.set_index("sample_id").loc[keep_ids].reset_index()
    elif limit:
        # small balanced subset for local smoke checks only
        df = df.groupby("domain", group_keys=False).apply(
            lambda g: g.sample(min(len(g), max(1, limit // 3)), random_state=0)).reset_index(drop=True)
    return df


def load_protocol(data, limit=None):
    d = {"client_train": read_split(data, "client_train", limit),
         "anchor_score": read_split(data, "anchor_score", limit)}
    ids = d["anchor_score"]["sample_id"].tolist()
    for s in PERTURB_SEEDS:
        d[f"anchor_score_perturbed_seed_{s}"] = read_split(data, f"anchor_score_perturbed_seed_{s}", keep_ids=ids)
        assert (d[f"anchor_score_perturbed_seed_{s}"]["label"].values == d["anchor_score"]["label"].values).all()
    for name in EVAL_SETS:
        d[name] = read_split(data, name, limit)
    return d


# ----------------------------------------------------------------------------- embed
def cmd_embed(args):
    from transformers import AutoModel, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d = load_protocol(args.data, args.limit)
    pairs = {}
    for df in d.values():
        for q, a in zip(df["question"], df["answer"]):
            pairs.setdefault(pair_key(q, a), (q, a))
    keys = sorted(pairs)
    log(f"{len(keys)} unique question/answer pairs; device={device}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for tag in args.backbones.split(","):
        name = DEFAULT_BACKBONES.get(tag, tag)
        target = out / f"emb_{tag}.npz"
        if target.exists():
            log(f"{target} exists, skipping")
            continue
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModel.from_pretrained(name).to(device).eval()
        order = sorted(range(len(keys)), key=lambda i: len(pairs[keys[i]][0]) + len(pairs[keys[i]][1]))
        dim = model.config.hidden_size
        mean_e = np.zeros((len(keys), dim), np.float16)
        cls_e = np.zeros((len(keys), dim), np.float16)
        t0 = time.time()
        with torch.inference_mode(), torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            for i in range(0, len(order), args.batch):
                idx = order[i:i + args.batch]
                qs = [pairs[keys[j]][0] for j in idx]
                ans = [pairs[keys[j]][1] for j in idx]
                b = tok(qs, ans, truncation=True, max_length=args.max_len, padding=True,
                        return_tensors="pt").to(device)
                h = model(**b).last_hidden_state.float()
                m = b["attention_mask"].unsqueeze(-1).float()
                mean_e[idx] = ((h * m).sum(1) / m.sum(1)).cpu().numpy().astype(np.float16)
                cls_e[idx] = h[:, 0].cpu().numpy().astype(np.float16)
                if (i // args.batch) % 50 == 0:
                    log(f"{tag}: {i + len(idx)}/{len(keys)} ({(i + len(idx)) / (time.time() - t0):.0f}/s)")
        tmp = out / f"emb_{tag}.tmp.npz"
        np.savez(tmp, keys=np.array(keys), mean=mean_e, cls=cls_e, model=name, max_len=args.max_len)
        os.replace(tmp, target)
        log(f"saved {target} in {time.time() - t0:.0f}s")


# ----------------------------------------------------------------------------- model / training
class Head(nn.Module):
    def __init__(self, dim, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 3))

    def forward(self, x):
        return self.net(x)


def get_vec(model):
    return torch.nn.utils.parameters_to_vector(model.parameters()).detach().clone()


@torch.no_grad()
def set_vec(model, vec):
    # COPY values into the parameters. torch.nn.utils.vector_to_parameters makes the
    # parameters *views* of `vec`, so local training would silently overwrite the
    # global model (bug found in results_core v1; see tests below).
    i = 0
    for p in model.parameters():
        n = p.numel()
        p.copy_(vec[i:i + n].view_as(p))
        i += n
    assert i == vec.numel()


def local_train(model, w_global, X, y, seed, epochs, mu=0.0):
    set_vec(model, w_global)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
    torch.manual_seed(seed)  # dropout stream
    gen = torch.Generator().manual_seed(seed)
    n = len(y)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen).to(X.device)
        for i in range(0, n, HP["batch"]):
            idx = perm[i:i + HP["batch"]]
            loss = F.cross_entropy(model(X[idx]), y[idx])
            if mu > 0:
                loss = loss + mu / 2 * (torch.nn.utils.parameters_to_vector(model.parameters()) - w_global).pow(2).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return get_vec(model)


@torch.no_grad()
def predict(model, w, X):
    set_vec(model, w)
    model.eval()
    return torch.cat([model(X[i:i + 8192]).argmax(1) for i in range(0, len(X), 8192)])


# ----------------------------------------------------------------------------- aggregation rules
def agg_weighted(W, weights):
    w = torch.tensor(weights, dtype=W.dtype, device=W.device)
    return (W * w[:, None]).sum(0)


def agg_median(W):
    s = W.sort(0).values
    k = W.shape[0]
    return (s[(k - 1) // 2] + s[k // 2]) / 2


def agg_trimmed(W, b):
    s = W.sort(0).values
    return s[b:W.shape[0] - b].mean(0)


def agg_multikrum(W, f):
    k = W.shape[0]
    D = torch.cdist(W, W).pow(2)
    m = k - f - 2
    scores = torch.stack([D[i][torch.arange(k, device=W.device) != i].sort().values[:m].sum() for i in range(k)])
    chosen = scores.argsort()[: k - f]
    sel = torch.zeros(k, device=W.device)
    sel[chosen] = 1
    return W[chosen].mean(0), (sel / sel.sum()).tolist()


def agg_fltrust(W, w_global, g0):
    G = W - w_global
    cos = F.cosine_similarity(G, g0[None], dim=1)
    ts = F.relu(cos)
    if ts.sum() == 0:
        return w_global.clone(), [0.0] * len(W)
    Gn = G * (g0.norm() / G.norm(dim=1).clamp_min(1e-12))[:, None]
    return w_global + (Gn * ts[:, None]).sum(0) / ts.sum(), (ts / ts.sum()).tolist()


def retention(clean, pert, eps):
    return min(1.0, max(0.0, 1 - abs(clean - pert) / max(clean, eps)))


# ----------------------------------------------------------------------------- scenarios
def client_assignment(df, partition):
    if partition == "domain3":
        return df["domain"].values
    if partition == "split8":
        out = df["domain"].values.copy().astype(object)
        it = df["domain"].values == "IT"
        out[it] = ["IT%d" % (stable_int(f) % 6 + 1) for f in df.loc[it, "family_id"]]
        return out
    raise ValueError(partition)


def apply_noise(y, clients, noise, seed):
    """noise = None or dict(targets=[...], rate=float, kind='sym'|'shift'). Exact count per client."""
    y = y.copy()
    changed = np.zeros(len(y), bool)
    if not noise:
        return y, changed
    for c in noise["targets"]:
        idx = np.flatnonzero(clients == c)
        rng = np.random.default_rng([seed, stable_int(c, noise["kind"], noise["rate"])])
        pick = rng.choice(idx, int(round(noise["rate"] * len(idx))), replace=False)
        if noise["kind"] == "sym":
            y[pick] = (y[pick] + rng.integers(1, 3, len(pick))) % 3
        elif noise["kind"] == "shift":
            y[pick] = (y[pick] + 1) % 3
        else:
            raise ValueError(noise["kind"])
        changed[pick] = True
    return y, changed


def noise_name(noise):
    if not noise:
        return "clean"
    return f"{'+'.join(noise['targets'])}-{noise['kind']}-{noise['rate']}"


def build_jobs(suite, backbones, seeds):
    jobs = []
    d3 = ["fedavg", "fedprox", "fedprox_mu1", "median", "fltrust", "ca_p1", "ca_p2", "ca_p3", "ca_alpha", "ca_beta"]
    s8 = d3 + ["trimmed", "krum"]
    if suite == "followup":  # pre-registered in 02_FOLLOWUP_PREREGISTRATION.md
        fm = ["fedavg", "uniform", "median", "fltrust", "ca_p2", "ca_q2", "ca_q8", "ca_d2"]
        conds = [("domain3", None)] + [("domain3", dict(targets=[t], rate=r, kind="sym"))
                                       for t in ["HR", "IT", "Business"] for r in [0.3, 0.5]]
        conds += [("split8", None), ("split8", dict(targets=["IT1"], rate=0.5, kind="sym")),
                  ("split8", dict(targets=["IT1", "IT2", "IT3"], rate=0.5, kind="shift"))]
        return [dict(backbone=bb, partition=p, noise=nz, method=m, seed=s)
                for bb in backbones for p, nz in conds for s in seeds for m in fm]
    if suite == "quick":
        conds = [("domain3", None), ("domain3", dict(targets=["HR"], rate=0.3, kind="sym")),
                 ("split8", dict(targets=["IT1", "IT2"], rate=0.5, kind="sym"))]
        for bb in backbones:
            for part, nz in conds:
                for m in (["fedavg", "fedprox", "median", "fltrust", "ca_p2"] + (["krum", "trimmed"] if part == "split8" else [])):
                    for s in seeds[:2]:
                        jobs.append(dict(backbone=bb, partition=part, noise=nz, method=m, seed=s))
        return jobs
    conds = [("domain3", None)]
    for tgt in ["HR", "IT", "Business"]:
        for r in [0.1, 0.3, 0.5]:
            conds.append(("domain3", dict(targets=[tgt], rate=r, kind="sym")))
    conds.append(("split8", None))
    for kind in ["sym", "shift"]:
        for m in [1, 2, 3]:
            conds.append(("split8", dict(targets=[f"IT{i}" for i in range(1, m + 1)], rate=0.5, kind=kind)))
    # ordering: most important first, so a partial study is still useful
    for bb in backbones:
        for s in seeds:
            for m in ["centralized", "local", "server_only"]:
                jobs.append(dict(backbone=bb, partition="domain3", noise=None, method=m, seed=s))
        for part, nz in conds:
            for s in seeds:
                for m in (d3 if part == "domain3" else s8):
                    jobs.append(dict(backbone=bb, partition=part, noise=nz, method=m, seed=s))
    return jobs


def job_id(j):
    return f"{j['backbone']}|{j['partition']}|{noise_name(j['noise'])}|{j['method']}|s{j['seed']}"


# ----------------------------------------------------------------------------- metrics
def metrics(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    cm = np.zeros((3, 3), int)
    np.add.at(cm, (y, p), 1)
    f1s, rec = [], []
    for c in LABELS:
        tp = cm[c, c]
        prec = tp / cm[:, c].sum() if cm[:, c].sum() else 0.0
        r = tp / cm[c].sum() if cm[c].sum() else 0.0
        rec.append(r)
        f1s.append(2 * prec * r / (prec + r) if prec + r else 0.0)
    return dict(acc=float((y == p).mean()), macro_f1=float(np.mean(f1s)), recall=[float(x) for x in rec],
                cm=cm.tolist())


# ----------------------------------------------------------------------------- one run
class Store:
    def __init__(self, data, emb_dir, backbone, pool, limit, device):
        z = np.load(Path(emb_dir) / f"emb_{backbone}.npz")
        index = {k: i for i, k in enumerate(z["keys"])}
        E = z[pool].astype(np.float32)
        self.d = load_protocol(data, limit)
        self.device = device

        def feats(df):
            rows = [index[pair_key(q, a)] for q, a in zip(df["question"], df["answer"])]
            return E[rows]

        anchor = feats(self.d["anchor_score"])
        self.mu, self.sd = anchor.mean(0), anchor.std(0) + 1e-6  # server-side statistics only
        T = lambda a: torch.tensor((a - self.mu) / self.sd, dtype=torch.float32, device=device)
        self.X = {k: T(feats(v)) for k, v in self.d.items()}
        self.y = {k: torch.tensor(v["label"].values, dtype=torch.long, device=device) for k, v in self.d.items()}
        self.dim = E.shape[1]


def run_job(job, st, preds_dir):
    t0 = time.time()
    dev = st.device
    seed, method = job["seed"], job["method"]
    train = st.d["client_train"]
    clients_arr = client_assignment(train, job["partition"])
    y_np, changed = apply_noise(train["label"].values, clients_arr, job["noise"], seed)
    y_all = torch.tensor(y_np, dtype=torch.long, device=dev)
    X_all = st.X["client_train"]
    names = sorted(set(clients_arr))
    idx = {c: torch.tensor(np.flatnonzero(clients_arr == c), device=dev) for c in names}
    n = {c: len(idx[c]) for c in names}

    torch.manual_seed(seed)
    model = Head(st.dim, HP["hidden"], HP["dropout"]).to(dev)
    w = get_vec(model)  # identical initialization for every method with this seed
    Xs, ys = st.X["anchor_score"], st.y["anchor_score"]
    pert_seed = PERTURB_SEEDS[(seed - 42) % 5]
    Xp = st.X[f"anchor_score_perturbed_seed_{pert_seed}"]
    rounds_log = []
    R, E = HP["rounds"], HP["local_epochs"]

    def acc(wv, X, y):
        return float((predict(model, wv, X) == y).float().mean())

    final = {}
    if method in ("centralized", "local", "server_only"):
        if method == "server_only":  # reference: model trained only on the server's anchor_score data
            final["server"] = local_train(model, w, Xs, ys, stable_int(seed, "server", "solo"), R * E)
        else:
            groups = {"pooled": torch.cat([idx[c] for c in names])} if method == "centralized" else idx
            for g, ix in groups.items():
                final[g] = local_train(model, w, X_all[ix], y_all[ix], stable_int(seed, g, "solo"), R * E)
    else:
        for r in range(1, R + 1):
            W, comp = [], {}
            for c in names:
                wc = local_train(model, w, X_all[idx[c]], y_all[idx[c]], stable_int(seed, r, c), E,
                                 HP["fedprox_mu"] if method == "fedprox" else 1.0 if method == "fedprox_mu1" else 0.0)
                W.append(wc)
                if method.startswith("ca_"):
                    a = acc(wc, Xs, ys)
                    ap = acc(wc, Xp, ys)
                    comp[c] = dict(alpha=a, beta=retention(a, ap, HP["beta_eps"]), A_pert=ap)
            W = torch.stack(W)
            ntot = sum(n.values())
            share = [n[c] / ntot for c in names]
            if method in ("fedavg", "fedprox", "fedprox_mu1"):
                weights, w = share, agg_weighted(W, share)
            elif method == "uniform":
                weights = [1 / len(names)] * len(names)
                w = agg_weighted(W, weights)
            elif method in ("ca_q2", "ca_q8", "ca_d2"):
                pw = {"ca_q2": 2, "ca_q8": 8, "ca_d2": 2}[method]
                S = [(math.sqrt(n[c]) if method == "ca_d2" else 1.0) * comp[c]["alpha"] ** pw for c in names]
                weights = [s / sum(S) for s in S] if sum(S) > 0 else share
                w = agg_weighted(W, weights)
            elif method == "median":
                weights, w = None, agg_median(W)
            elif method == "trimmed":
                weights, w = None, agg_trimmed(W, max(1, int(HP["trim_frac"] * len(names))))
            elif method == "krum":
                w, weights = agg_multikrum(W, HP["krum_f"])
            elif method == "fltrust":
                g0 = local_train(model, w, Xs, ys, stable_int(seed, r, "server"), E) - w
                w, weights = agg_fltrust(W, w, g0)
            elif method.startswith("ca_"):
                p = {"ca_p1": 1, "ca_p2": 2, "ca_p3": 3, "ca_alpha": 1, "ca_beta": 1}[method]
                q = {c: (comp[c]["alpha"] * comp[c]["beta"] if method in ("ca_p1", "ca_p2", "ca_p3")
                         else comp[c]["alpha"] if method == "ca_alpha" else comp[c]["beta"]) for c in names}
                S = [n[c] * q[c] ** p for c in names]
                weights = [s / sum(S) for s in S] if sum(S) > 0 else share
                w = agg_weighted(W, weights)
            else:
                raise ValueError(method)
            rounds_log.append(dict(round=r, anchor_eval_acc=acc(w, st.X["anchor_eval"], st.y["anchor_eval"]),
                                   weights=dict(zip(names, weights)) if weights is not None else None,
                                   competency=comp or None))
        final["global"] = w

    result = dict(job_id=job_id(job), code_sha256=CODE_SHA, **{k: job[k] for k in ("backbone", "partition", "method", "seed")},
                  condition=noise_name(job["noise"]), noise=job["noise"], clients=n,
                  n_noisy=int(changed.sum()), hp=HP, rounds=rounds_log, eval={})
    pred_store = {}
    for g, wg in final.items():
        result["eval"][g] = {}
        for es in EVAL_SETS:
            p = predict(model, wg, st.X[es]).cpu().numpy()
            y = st.d[es]["label"].values
            m = metrics(y, p)
            dom = st.d[es]["domain"].values
            m["domain_acc"] = {dd: float((p[dom == dd] == y[dom == dd]).mean()) for dd in sorted(set(dom))}
            result["eval"][g][es] = m
            pred_store[f"{g}__{es}"] = p.astype(np.int8)
    fn = hashlib.sha1(result["job_id"].encode()).hexdigest()[:16]
    np.savez_compressed(Path(preds_dir) / f"{fn}.npz", **pred_store)
    result["pred_file"] = f"{fn}.npz"
    result["seconds"] = round(time.time() - t0, 2)
    return result


CODE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def self_test():
    """Guards against the parameter-aliasing bug and checks the aggregation rules."""
    torch.manual_seed(0)
    m = Head(16, 8, 0.0)
    w = get_vec(m)
    w0 = w.clone()
    X, y = torch.randn(512, 16), torch.randint(0, 3, (512,))
    a = local_train(m, w, X, y, 1, 1, 0.0)
    assert torch.equal(w, w0), "global vector modified by local training"
    a2 = local_train(m, w, X, y, 1, 1, 0.0)
    assert torch.equal(a, a2), "two clients from the same global start must match"
    b = local_train(m, w, X, y, 1, 1, 1.0)
    assert not torch.equal(a, b) and (b - w).norm() < (a - w).norm(), "FedProx term inactive"
    g0 = local_train(m, w, X, y, 2, 1) - w
    assert g0.norm() > 0, "FLTrust server update is zero"
    W = torch.stack([a, a2, b])
    _, ts = agg_fltrust(W, w, g0)
    assert sum(ts) > 0.99, "FLTrust trust scores all zero"
    assert torch.allclose(agg_weighted(W, [1 / 3] * 3), W.mean(0), atol=1e-6)
    assert torch.allclose(agg_median(W), W.sort(0).values[1])


def cmd_run(args):
    self_test()
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    out = Path(args.out)
    (out / "preds").mkdir(parents=True, exist_ok=True)
    cfg_file = out / "study_config.json"
    if cfg_file.exists() and json.loads(cfg_file.read_text()).get("code_sha256") != CODE_SHA:
        sys.exit(f"{out} was produced by different code. Use a NEW --out folder; results must not be mixed.")
    res_file = out / "results.jsonl"
    done = set()
    if res_file.exists():
        for line in res_file.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["job_id"])
            except Exception:
                pass
    if args.rounds:
        HP["rounds"] = args.rounds
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    jobs = [j for j in build_jobs(args.suite, args.backbones.split(","), seeds) if job_id(j) not in done]
    log(f"device={device}; {len(done)} done, {len(jobs)} remaining; hp={HP}")
    (out / "study_config.json").write_text(json.dumps(dict(code_sha256=CODE_SHA, suite=args.suite, seeds=seeds, hp=HP, pool=args.pool,
                                                           backbones=args.backbones, limit=args.limit), indent=1))
    stores = {}
    t_start = time.time()
    for k, j in enumerate(jobs):
        if j["backbone"] not in stores:
            stores.clear()
            stores[j["backbone"]] = Store(args.data, args.emb, j["backbone"], args.pool, args.limit, device)
        r = run_job(j, stores[j["backbone"]], out / "preds")
        with res_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        el = time.time() - t_start
        g = "global" if "global" in r["eval"] else next(iter(r["eval"]))
        log(f"[{k + 1}/{len(jobs)}] {r['job_id']} ctrl={r['eval'][g]['controlled_test']['acc']:.4f} "
            f"ood={r['eval'][g]['ood_test']['acc']:.4f} {r['seconds']}s | ETA {el / (k + 1) * (len(jobs) - k - 1) / 60:.0f} min")
        if args.max_jobs and k + 1 >= args.max_jobs:
            break
    log("run finished")


# ----------------------------------------------------------------------------- summary
def cmd_summarize(args):
    from scipy import stats
    out = Path(args.out)
    rows = [json.loads(l) for l in (out / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    flat = []
    for r in rows:
        for g, ev in r["eval"].items():
            rec = dict(backbone=r["backbone"], partition=r["partition"], condition=r["condition"],
                       method=r["method"] if g == "global" else f"{r['method']}:{g}", seed=r["seed"])
            for es, m in ev.items():
                rec[f"{es}_acc"] = m["acc"]
                rec[f"{es}_f1"] = m["macro_f1"]
                for dd, v in m["domain_acc"].items():
                    rec[f"{es}_acc_{dd}"] = v
            last = r["rounds"][-1] if r["rounds"] else {}
            if last.get("weights") and r.get("noise"):
                rec["noisy_client_weight"] = sum(last["weights"][c] for c in r["noise"]["targets"])
            flat.append(rec)
    df = pd.DataFrame(flat)
    df.to_csv(out / "all_runs_flat.csv", index=False)
    keys = ["backbone", "partition", "condition", "method"]
    metric_cols = [c for c in df.columns if c.endswith("_acc") or c.endswith("_f1") or c == "noisy_client_weight"]
    agg = df.groupby(keys)[metric_cols].agg(["mean", lambda s: s.std(ddof=1), "count"])
    agg.columns = [f"{a}_{'sd' if b == '<lambda_0>' else b}" for a, b in agg.columns]
    agg.reset_index().to_csv(out / "summary_mean_sd.csv", index=False)

    tests = []
    for (bb, part, cond), g in df.groupby(["backbone", "partition", "condition"]):
        piv = {m: s.set_index("seed") for m, s in g.groupby("method")}
        for ca in [m for m in piv if m.startswith("ca_")]:
            for base in [m for m in piv if not m.startswith("ca_") and ":" not in m and m != "centralized"]:
                for col in ["controlled_test_acc", "ood_test_acc", "length_matched_acc"]:
                    a, b = piv[ca][col].align(piv[base][col], join="inner")
                    if len(a) < 3:
                        continue
                    diff = (a - b).values
                    t = stats.ttest_rel(a, b)
                    try:
                        wpv = stats.wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
                    except ValueError:
                        wpv = float("nan")
                    half = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / math.sqrt(len(diff))
                    tests.append(dict(backbone=bb, partition=part, condition=cond, method=ca, baseline=base,
                                      metric=col, n=len(diff), mean_diff_pp=100 * diff.mean(),
                                      ci95_low_pp=100 * (diff.mean() - half), ci95_high_pp=100 * (diff.mean() + half),
                                      paired_t_p=t.pvalue, wilcoxon_p=wpv, wins=int((diff > 0).sum()),
                                      losses=int((diff < 0).sum())))
    tt = pd.DataFrame(tests)
    if len(tt):
        # Holm correction within each metric family
        tt["holm_p"] = np.nan
        for col, g in tt.groupby("metric"):
            order = g["paired_t_p"].fillna(1).sort_values()
            m = len(order)
            adj, prev = {}, 0
            for i, (ix, p) in enumerate(order.items()):
                prev = max(prev, min(1, (m - i) * p))
                adj[ix] = prev
            tt.loc[list(adj), "holm_p"] = pd.Series(adj)
    tt.to_csv(out / "paired_tests.csv", index=False)

    lines = ["# Study summary (mean ± sample SD over seeds; accuracies in %)\n"]
    for (bb, part, cond), g in df.groupby(["backbone", "partition", "condition"]):
        lines.append(f"\n## {bb} / {part} / {cond}\n")
        lines.append("| method | n | anchor_eval | controlled | OOD | length-matched | controlled macro-F1 | noisy-client weight |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for m, s in g.groupby("method"):
            f = lambda c: f"{100 * s[c].mean():.2f} ± {100 * s[c].std(ddof=1):.2f}" if c in s and s[c].notna().any() else "–"
            w = f"{s['noisy_client_weight'].mean():.4f}" if "noisy_client_weight" in s and s["noisy_client_weight"].notna().any() else "–"
            lines.append(f"| {m} | {len(s)} | {f('anchor_eval_acc')} | {f('controlled_test_acc')} | {f('ood_test_acc')} | "
                         f"{f('length_matched_acc')} | {f('controlled_test_f1')} | {w} |")
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    log(f"summarized {len(rows)} runs -> summary.md, summary_mean_sd.csv, paired_tests.csv, all_runs_flat.csv")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed")
    e.add_argument("--data", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--backbones", default="distilbert,minilm")
    e.add_argument("--batch", type=int, default=256)
    e.add_argument("--max-len", type=int, default=128)
    e.add_argument("--limit", type=int, default=None, help="smoke-test subset only")
    r = sub.add_parser("run")
    r.add_argument("--data", required=True)
    r.add_argument("--emb", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--suite", default="core", choices=["quick", "core", "followup"])
    r.add_argument("--backbones", default="distilbert,minilm")
    r.add_argument("--pool", default="mean", choices=["mean", "cls"])
    r.add_argument("--seeds", type=int, default=10)
    r.add_argument("--seed-start", type=int, default=42)
    r.add_argument("--rounds", type=int, default=None)
    r.add_argument("--limit", type=int, default=None, help="smoke-test subset only")
    r.add_argument("--max-jobs", type=int, default=None)
    r.add_argument("--cpu", action="store_true")
    s = sub.add_parser("summarize")
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    {"embed": cmd_embed, "run": cmd_run, "summarize": cmd_summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
