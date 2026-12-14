"""Step 12b: BFV encrypted inference for full-feature LR on MIMIC-III/IV.
  python 12b_bfv_tabular_lr.py --dataset mimic4 --grid 12x10 --preset precise --workers 4
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd

ROOT_REPO = Path(__file__).resolve().parent.parent
if str(ROOT_REPO) not in sys.path:
    sys.path.insert(0, str(ROOT_REPO))

import config as C
from common.bfv_context import make_bfv_context, get_preset_scales
from common.bfv_inference import bfv_lr_forward
from common.metrics import compute_split_metrics

W_GLOBAL = None
CTX_GLOBAL = None
SX, SW = 64, 64


def init_worker(preset, weights):
    global W_GLOBAL, CTX_GLOBAL, SX, SW
    W_GLOBAL = weights
    CTX_GLOBAL = make_bfv_context(preset, galois=True)
    SX, SW = get_preset_scales(preset)


def infer(x):
    z_enc, total_scale = bfv_lr_forward(CTX_GLOBAL, W_GLOBAL["w"], W_GLOBAL["b"], x, scale_x=SX, scale_w=SW)
    return float(z_enc.decrypt()[0]) / total_scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mimic3", "mimic4"], default=C.DATASET)
    ap.add_argument("--vitals", type=int, choices=[5, 10], default=C.N_VITALS)
    ap.add_argument("--grid", default=None)
    ap.add_argument("--preset", default="precise", choices=list(C.PRESETS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--split", default="all", choices=["all", "train", "val", "test"])
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=500)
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

    print(f"[BFV] LR-full | {C.TAG} | preset {a.preset} | split {a.split}: {len(y)} patients")
    cache = C.REPORT / f"cache_lr_{C.TAG}_{a.preset}_{a.split}_{len(y)}"
    cache.mkdir(exist_ok=True)
    t0 = time.time()
    done_now = 0
    with Pool(a.workers, initializer=init_worker, initargs=(a.preset, W)) as p:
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

    thr = W["threshold"]
    metrics_summary = compute_split_metrics(y, lp, le, split, threshold=thr)
    overall = metrics_summary["overall"]
    res = dict(
        scheme="BFV", model="lr_full", tag=C.TAG, dataset=C.DATASET, grid=list(C.GRID),
        preset=a.preset, split=a.split, threshold=thr,
        sec_per_patient_wall=(dt / done_now if done_now else None),
        total_sec=dt, workers=a.workers,
        **overall, per_split=metrics_summary["per_split"],
    )
    print(json.dumps(res, indent=2))
    out_name = f"bfv_lr_{C.TAG}_{a.preset}_{a.split}_{len(y)}"
    json.dump(res, open(C.REPORT / f"{out_name}.json", "w"), indent=2)
    pd.DataFrame(dict(stay_id=sid, split=split, y=y, plain_logit=lp, enc_logit=le)).to_csv(
        C.REPORT / f"predictions_lr_{C.TAG}_{a.preset}_{a.split}_{len(y)}.csv", index=False
    )


if __name__ == "__main__":
    main()
