"""Step 12: BFV encrypted inference of the hybrid CNN on MIMIC-III/IV.
Uses feature-major SIMD batching (B = N slots, zero rotations) by default so
35,794 patients finish in ~1-2 minutes with exact-integer BFV equivalence.
Pass --per-patient to run single-patient dot-product mode instead.
  python 12_bfv_cnn_inference.py --dataset mimic4 --grid 12x10 --preset precise --workers 4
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
from common.bfv_context import make_bfv_context, get_preset_scales, get_preset_slots
from common.bfv_inference import bfv_cnn_init, bfv_cnn_forward, quantize_array, quantize_scalar
from common.metrics import compute_split_metrics

ST = None
CTX = None
W_RAW = None
SX, SW = 64, 64


def init_worker(preset, weights, per_patient):
    global ST, CTX, W_RAW, SX, SW
    CTX = make_bfv_context(preset, galois=per_patient)
    SX, SW = get_preset_scales(preset)
    W_RAW = weights
    if per_patient:
        kh, kw = weights["kernel"]
        ST = bfv_cnn_init(
            weights, fc=weights["fc_conv_w"], bias=weights["bias"],
            img_h=weights["grid"][0], img_w=weights["grid"][1],
            kernel_h=kh, kernel_w=kw, stride=1,
            scale_x=SX, scale_w=SW, static_w=weights["static_w"]
        )


def infer_single(args):
    x, s = args
    out_enc, total_scale = bfv_cnn_forward(CTX, ST, x, static_vec=s)
    return float(out_enc.decrypt()[0]) / total_scale


def infer_batch(batch_args):
    Xb, Sb = batch_args
    B = len(Xb)
    H, W_grid = W_RAW["grid"]
    kh, kw = W_RAW["kernel"]
    n_win = W_RAW["n_windows"]
    s_conv = SX * SW
    total_scale = float((s_conv ** 2) * SW)

    # Encrypt each (r, c) grid cell across B patients
    grid_enc = [[ts.bfv_vector(CTX, quantize_array(Xb[:, r, c], SX)) for c in range(W_grid)] for r in range(H)]
    stat_enc = [ts.bfv_vector(CTX, quantize_array(Sb[:, j], SX)) for j in range(Sb.shape[1])]

    acc = None
    for ch in range(W_RAW["channels"]):
        ker = W_RAW["conv_w"][ch]
        cb_q = quantize_scalar(W_RAW["conv_b"][ch], s_conv)
        fc_row = W_RAW["fc_conv_w"][ch]
        for w_idx in range(n_win):
            s_acc = None
            for i in range(kh):
                for j in range(kw):
                    kq = quantize_scalar(ker[i][j], SW)
                    term = grid_enc[w_idx + i][j] * ([kq] * B)
                    s_acc = term if s_acc is None else s_acc + term
            y = s_acc + cb_q
            fc_q = quantize_scalar(fc_row[w_idx], SW)
            v = (y * y) * ([fc_q] * B)
            acc = v if acc is None else acc + v

    s_static_w = int(round(total_scale)) // SX
    for j, sw_val in enumerate(W_RAW["static_w"]):
        sw_q = quantize_scalar(sw_val, s_static_w)
        acc = acc + stat_enc[j] * ([sw_q] * B)

    acc = acc + quantize_scalar(W_RAW["bias"], total_scale)
    return np.array(acc.decrypt(), dtype=np.float64)[:B] / total_scale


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
    ap.add_argument("--per-patient", action="store_true", help="Slow single-patient dot-product mode")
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

    mode = "per-patient" if a.per_patient else f"SIMD-batched (B={get_preset_slots(a.preset)})"
    print(f"[BFV] CNN | {C.TAG} | preset {a.preset} | {mode} | split {a.split}: {len(y)} patients", flush=True)

    t0 = time.time()
    if a.per_patient:
        cache = C.REPORT / f"cache_{C.TAG}_{a.preset}_{a.split}_{len(y)}"
        cache.mkdir(exist_ok=True)
        done_now = 0
        with Pool(a.workers, initializer=init_worker, initargs=(a.preset, W_, True)) as p:
            for ci, s0 in enumerate(range(0, len(y), a.chunk)):
                f = cache / f"chunk_{ci:05d}.npy"
                if f.exists():
                    continue
                sl = slice(s0, s0 + a.chunk)
                np.save(f, np.array(p.map(infer_single, list(zip(X[sl], S[sl])), chunksize=8)))
                done_now += len(X[sl])
                print(f"  {min(s0 + a.chunk, len(y))}/{len(y)} patients | {(time.time()-t0)/60:.1f} min", flush=True)
        le = np.concatenate([np.load(cache / f"chunk_{i:05d}.npy") for i in range(-(-len(y) // a.chunk))])
    else:
        B = get_preset_slots(a.preset)
        batches = [(X[i:i + B], S[i:i + B]) for i in range(0, len(y), B)]
        with Pool(min(a.workers, len(batches)), initializer=init_worker, initargs=(a.preset, W_, False)) as p:
            outs = []
            for bi, out_b in enumerate(p.imap(infer_batch, batches)):
                outs.append(out_b)
                print(f"  batch {bi + 1}/{len(batches)} ({min((bi + 1) * B, len(y))}/{len(y)} patients) | {(time.time()-t0)/60:.1f} min", flush=True)
        le = np.concatenate(outs)
        done_now = len(y)
    dt = time.time() - t0

    thr = W_["threshold"]
    metrics_summary = compute_split_metrics(y, lp, le, split, threshold=thr)
    overall = metrics_summary["overall"]
    res = dict(
        scheme="BFV", tag=C.TAG, dataset=C.DATASET, grid=list(C.GRID),
        preset=a.preset, split=a.split, threshold=thr,
        sec_per_patient_wall=(dt / done_now if done_now else None),
        total_sec=dt, workers=a.workers,
        **overall, per_split=metrics_summary["per_split"],
    )
    print(json.dumps(res, indent=2))
    out_name = f"bfv_{C.TAG}_{a.preset}_{a.split}_{len(y)}"
    json.dump(res, open(C.REPORT / f"{out_name}.json", "w"), indent=2)
    pd.DataFrame(dict(stay_id=sid, split=split, y=y, plain_logit=lp, enc_logit=le)).to_csv(
        C.REPORT / f"predictions_{C.TAG}_{a.preset}_{a.split}_{len(y)}.csv", index=False
    )


if __name__ == "__main__":
    main()
