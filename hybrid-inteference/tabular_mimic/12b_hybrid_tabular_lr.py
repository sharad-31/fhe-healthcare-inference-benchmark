"""Step 12b: Hybrid (CKKS + TFHE PBS) encrypted inference for full-feature LR on MIMIC-III/IV.
  python 12b_hybrid_tabular_lr.py --dataset mimic4 --grid 12x10 --preset standard --workers 4
  python 12b_hybrid_tabular_lr.py --dataset mimic4 --grid 12x10 --preset standard --tfhe-decision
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

W_GLOBAL = None
CTX_GLOBAL = None
LWE_SK = None
TFHE_DEC = False
THR_LOGIT = 0.0
RNG = None


def init_worker(preset, weights, tfhe_decision, thr_logit):
    global W_GLOBAL, CTX_GLOBAL, LWE_SK, TFHE_DEC, THR_LOGIT, RNG
    W_GLOBAL = weights
    CTX_GLOBAL = make_ckks_context(preset, galois=True)
    LWE_SK = make_lwe_key(seed=42)
    TFHE_DEC = tfhe_decision
    THR_LOGIT = thr_logit
    RNG = np.random.default_rng(123)


def infer(x):
    enc_x = ts.ckks_vector(CTX_GLOBAL, x.tolist())
    z = enc_x.dot(W_GLOBAL["w"]) + W_GLOBAL["b"]
    if TFHE_DEC:
        lwe_ct = ckks_to_lwe(z + (-THR_LOGIT), LWE_SK, bound=32.0, rng=RNG)
        dec_lwe = tfhe_pbs_sign(lwe_ct, LWE_SK, rng=RNG)
        return lwe_decrypt_float(dec_lwe, LWE_SK)
    return float(z.decrypt()[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mimic3", "mimic4"], default=C.DATASET)
    ap.add_argument("--vitals", type=int, choices=[5, 10], default=C.N_VITALS)
    ap.add_argument("--grid", default=None)
    ap.add_argument("--preset", default="standard", choices=list(C.PRESETS))
    ap.add_argument("--tfhe-decision", action="store_true")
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

    W = json.load(open(C.MODELS / f"lr_full_{C.TAG}.json"))
    t = np.load(C.MODELS / f"eval_lr_{C.TAG}.npz", allow_pickle=True)
    F, y, lp, split, sid = t["F"], t["y"], t["logit"], t["split"], t["stay_id"]
    idx = np.arange(len(y)) if a.split == "all" else np.where(split == a.split)[0]
    if a.n:
        idx = idx[:a.n]
    F, y, lp, split, sid = F[idx], y[idx], lp[idx], split[idx], sid[idx]

    thr = W["threshold"]
    thr_logit = float(np.log(thr / (1 - thr)))
    print(f"[HYBRID] LR-full | {C.TAG} | preset {a.preset} | tfhe_decision={a.tfhe_decision} | split {a.split}: {len(y)} patients")

    suffix = "_tfhe_dec" if a.tfhe_decision else ""
    cache = C.REPORT / f"cache_lr_{C.TAG}{suffix}_{a.preset}_{a.split}_{len(y)}"
    cache.mkdir(exist_ok=True)
    t0 = time.time()
    done_now = 0
    with Pool(a.workers, initializer=init_worker, initargs=(a.preset, W, a.tfhe_decision, thr_logit)) as p:
        for ci, s0 in enumerate(range(0, len(y), a.chunk)):
            f = cache / f"chunk_{ci:05d}.npy"
            if f.exists():
                continue
            sl = slice(s0, s0 + a.chunk)
            np.save(f, np.array(p.map(infer, list(F[sl]), chunksize=16)))
            done_now += len(F[sl])
            print(f"  {min(s0 + a.chunk, len(y))}/{len(y)} patients | {(time.time()-t0)/60:.1f} min", flush=True)
    dt = time.time() - t0
    le = np.concatenate([np.load(cache / f"chunk_{i:05d}.npy") for i in range(-(-len(y) // a.chunk))])

    if a.tfhe_decision:
        cp, ce = (lp >= thr_logit), (le >= 0)
        res = dict(
            scheme="HYBRID_CKKS_TFHE", model="lr_full", tag=C.TAG, dataset=C.DATASET, grid=list(C.GRID),
            preset=a.preset, split=a.split, tfhe_decision=True, n=len(y),
            class_flips=int((cp != ce).sum()),
            acc_plain=float((cp == y).mean()), acc_enc=float((ce == y).mean()),
            saturated_fraction=float((np.abs(le) >= 0.9).mean()),
            sec_per_patient_wall=(dt / done_now if done_now else None), total_sec=dt,
        )
    else:
        metrics_summary = compute_split_metrics(y, lp, le, split, threshold=thr)
        res = dict(
            scheme="HYBRID_CKKS_TFHE", model="lr_full", tag=C.TAG, dataset=C.DATASET, grid=list(C.GRID),
            preset=a.preset, split=a.split, tfhe_decision=False, threshold=thr,
            sec_per_patient_wall=(dt / done_now if done_now else None), total_sec=dt,
            **metrics_summary["overall"], per_split=metrics_summary["per_split"],
        )
    print(json.dumps(res, indent=2))
    json.dump(res, open(C.REPORT / f"hybrid_lr_{C.TAG}{suffix}_{a.preset}_{a.split}_{len(y)}.json", "w"), indent=2)
    pd.DataFrame(dict(stay_id=sid, split=split, y=y, plain_logit=lp, enc_out=le)).to_csv(
        C.REPORT / f"predictions_lr_{C.TAG}{suffix}_{a.preset}_{a.split}_{len(y)}.csv", index=False
    )


if __name__ == "__main__":
    main()
