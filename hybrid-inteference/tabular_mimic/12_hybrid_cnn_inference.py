"""Step 12: Hybrid (CKKS + TFHE PBS) inference of the hybrid CNN on MIMIC-III/IV.
  python 12_hybrid_cnn_inference.py --dataset mimic4 --grid 12x10 --preset standard --workers 4
  python 12_hybrid_cnn_inference.py --dataset mimic4 --grid 12x10 --preset standard --tfhe-decision
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
import tenseal as ts

ROOT_REPO = Path(__file__).resolve().parent.parent
if str(ROOT_REPO) not in sys.path:
    sys.path.insert(0, str(ROOT_REPO))

import config as C
from common.hybrid_context import make_ckks_context
from common.tfhe_bridge import make_lwe_key, ckks_to_lwe, tfhe_pbs_sign, lwe_decrypt_float
from common.metrics import compute_split_metrics

W = None
CTX = None
LWE_SK = None
TFHE_DEC = False
THR_LOGIT = 0.0
RNG = None


def init_worker(preset, weights, tfhe_decision, thr_logit):
    global W, CTX, LWE_SK, TFHE_DEC, THR_LOGIT, RNG
    W = weights
    CTX = make_ckks_context(preset, galois=True)
    LWE_SK = make_lwe_key(seed=42)
    TFHE_DEC = tfhe_decision
    THR_LOGIT = thr_logit
    RNG = np.random.default_rng(123)


def infer(args):
    x, s = args
    kh, kw = W["kernel"]
    enc_x, wn = ts.im2col_encoding(CTX, x.tolist(), kw, kh, 1)
    assert wn == W["n_windows"]
    enc_s = ts.ckks_vector(CTX, s.tolist())
    acc = None
    for c in range(W["channels"]):
        y = enc_x.conv2d_im2col(W["conv_w"][c], wn) + W["conv_b"][c]
        y = y.square().dot(W["fc_conv_w"][c])
        acc = y if acc is None else acc + y
    out = acc + enc_s.dot(W["static_w"]) + W["bias"]
    if TFHE_DEC:
        out_centered = out + (-THR_LOGIT)
        lwe_ct = ckks_to_lwe(out_centered, LWE_SK, bound=32.0, rng=RNG)
        dec_lwe = tfhe_pbs_sign(lwe_ct, LWE_SK, rng=RNG)
        return lwe_decrypt_float(dec_lwe, LWE_SK)
    return float(out.decrypt()[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mimic3", "mimic4"], default=C.DATASET)
    ap.add_argument("--vitals", type=int, choices=[5, 10], default=C.N_VITALS)
    ap.add_argument("--grid", default=None)
    ap.add_argument("--preset", default="standard", choices=list(C.PRESETS))
    ap.add_argument("--tfhe-decision", action="store_true", help="Evaluate exact threshold via TFHE PBS")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--split", default="all", choices=["all", "train", "val", "test"])
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=2000)
    a = ap.parse_args()
    if a.grid:
        a.vitals = int(a.grid.split("x")[1])
    C.DATASET = a.dataset
    C.N_VITALS = a.vitals
    C.GRID = (C.N_BINS, C.N_VITALS)
    C.KERNEL_W = C.N_VITALS
    C.TAG = f"{C.DATASET}_{C.N_BINS}x{C.N_VITALS}_{C.TARGET}"

    W_ = json.load(open(C.MODELS / f"cnn_{C.TAG}.json"))
    t = np.load(C.MODELS / f"eval_{C.TAG}.npz", allow_pickle=True)
    X, S, y, lp, split, sid = (t[k] for k in ("X", "S", "y", "logit", "split", "stay_id"))
    idx = np.arange(len(y)) if a.split == "all" else np.where(split == a.split)[0]
    if a.n:
        idx = idx[:a.n]
    X, S, y, lp, split, sid = X[idx], S[idx], y[idx], lp[idx], split[idx], sid[idx]

    thr = W_["threshold"]
    thr_logit = float(np.log(thr / (1 - thr)))
    print(f"[HYBRID] CNN | {C.TAG} | preset {a.preset} | tfhe_decision={a.tfhe_decision} | split {a.split}: {len(y)} patients")

    suffix = "_tfhe_dec" if a.tfhe_decision else ""
    cache = C.REPORT / f"cache_{C.TAG}{suffix}_{a.preset}_{a.split}_{len(y)}"
    cache.mkdir(exist_ok=True)
    t0 = time.time()
    done_now = 0
    with Pool(a.workers, initializer=init_worker, initargs=(a.preset, W_, a.tfhe_decision, thr_logit)) as p:
        for ci, s0 in enumerate(range(0, len(y), a.chunk)):
            f = cache / f"chunk_{ci:05d}.npy"
            if f.exists():
                continue
            sl = slice(s0, s0 + a.chunk)
            np.save(f, np.array(p.map(infer, list(zip(X[sl], S[sl])), chunksize=8)))
            done_now += len(X[sl])
            print(f"  {min(s0 + a.chunk, len(y))}/{len(y)} patients | {(time.time()-t0)/60:.1f} min", flush=True)
    dt = time.time() - t0
    le = np.concatenate([np.load(cache / f"chunk_{i:05d}.npy") for i in range(-(-len(y) // a.chunk))])

    if a.tfhe_decision:
        cp, ce = (lp >= thr_logit), (le >= 0)
        res = dict(
            scheme="HYBRID_CKKS_TFHE", tag=C.TAG, dataset=C.DATASET, grid=list(C.GRID),
            preset=a.preset, split=a.split, tfhe_decision=True, n=len(y),
            class_flips=int((cp != ce).sum()),
            acc_plain=float((cp == y).mean()), acc_enc=float((ce == y).mean()),
            saturated_fraction=float((np.abs(le) >= 0.9).mean()),
            sec_per_patient_wall=(dt / done_now if done_now else None), total_sec=dt,
        )
    else:
        metrics_summary = compute_split_metrics(y, lp, le, split, threshold=thr)
        res = dict(
            scheme="HYBRID_CKKS_TFHE", tag=C.TAG, dataset=C.DATASET, grid=list(C.GRID),
            preset=a.preset, split=a.split, tfhe_decision=False, threshold=thr,
            sec_per_patient_wall=(dt / done_now if done_now else None), total_sec=dt,
            **metrics_summary["overall"], per_split=metrics_summary["per_split"],
        )
    print(json.dumps(res, indent=2))
    json.dump(res, open(C.REPORT / f"hybrid_{C.TAG}{suffix}_{a.preset}_{a.split}_{len(y)}.json", "w"), indent=2)
    pd.DataFrame(dict(stay_id=sid, split=split, y=y, plain_logit=lp, enc_out=le)).to_csv(
        C.REPORT / f"predictions_{C.TAG}{suffix}_{a.preset}_{a.split}_{len(y)}.csv", index=False
    )


if __name__ == "__main__":
    main()
