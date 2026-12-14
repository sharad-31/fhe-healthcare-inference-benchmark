"""Step 14 (Contribution 3): BFV ENCRYPTED THRESHOLD DECISION (LR or CNN).
Evaluates f(x) = 1.5x - 0.5x^3 in BFV fixed-point integers.
For CNN, uses SIMD-batched evaluation by default so 4,079 test images finish in ~1-2 min.
  python 14_bfv_threshold.py --model cnn --preset deep --iters 1 --split test --workers 4
  python 14_bfv_threshold.py --model lr  --preset deep --iters 1 --split test --workers 4
"""
import argparse
import json
import time
from multiprocessing import Pool
import numpy as np
import pandas as pd
import tenseal as ts
import config as C
import common as K

G = {}


def init_worker(model, preset, W, F, iters, per_patient):
    galois = per_patient or (model == "lr")
    ctx = K.make_ctx(preset, galois=galois)
    sx, sw = (16, 16) if model == "lr" else (8, 8)
    G.update(model=model, ctx=ctx, W=W, F=F, iters=iters, sx=sx, sw=sw)
    if model == "cnn" and per_patient:
        G["st"] = K.cnn_init(W, fc=F["fc"], bias=F["bias"], img_h=C.IMG, img_w=C.IMG,
                             kernel_h=C.KERNEL, kernel_w=C.KERNEL, stride=C.STRIDE,
                             scale_x=sx, scale_w=sw)


def decide_single(x):
    ctx = G["ctx"]
    if G["model"] == "cnn":
        z_enc, z_scale = K.bfv_cnn_forward(ctx, G["st"], x)
    else:
        z_enc, z_scale = K.bfv_lr_forward(ctx, G["F"]["w"], G["F"]["b"], x, scale_x=G["sx"], scale_w=G["sw"])
    out_enc, out_scale = K.sign_poly_bfv(z_enc, z_scale, G["iters"])
    return float(out_enc.decrypt()[0]) / out_scale


def decide_cnn_batch(Xb):
    ctx, W, F, sx, sw = G["ctx"], G["W"], G["F"], G["sx"], G["sw"]
    B = len(Xb)
    pix = [[ts.bfv_vector(ctx, K.quantize_array(Xb[:, r, c], sx)) for c in range(C.IMG)] for r in range(C.IMG)]
    S, Kk = C.STRIDE, C.KERNEL
    s_conv = sx * sw
    total_scale = float((s_conv ** 2) * sw)
    z = None
    for ch in range(W["channels"]):
        ker = W["conv_w"][ch]
        cb_q = K.quantize_scalar(W["conv_b"][ch], s_conv)
        for a in range(C.SIDE):
            for b_ in range(C.SIDE):
                s = None
                for i in range(Kk):
                    for j in range(Kk):
                        kq = K.quantize_scalar(ker[i][j], sw)
                        term = pix[a * S + i][b_ * S + j] * ([kq] * B)
                        s = term if s is None else s + term
                s_b = s + cb_q
                fc_q = K.quantize_scalar(F["fc"][ch][a * C.SIDE + b_], sw)
                v = (s_b * s_b) * ([fc_q] * B)
                z = v if z is None else z + v
    z = z + K.quantize_scalar(F["bias"], total_scale)
    out_enc, out_scale = K.sign_poly_bfv(z, total_scale, G["iters"])
    return np.array(out_enc.decrypt(), dtype=np.float64)[:B] / out_scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lr", choices=["cnn", "lr"])
    ap.add_argument("--preset", default="deep", choices=["precise", "deep"])
    ap.add_argument("--iters", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--split", default="all", choices=["all", "train", "val", "test"])
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--scale-pct", type=float, default=100.0)
    ap.add_argument("--per-patient", action="store_true")
    a = ap.parse_args()

    W, d, t_logit, scale, _ = K.load_eval(a.model, a.split, a.n, a.scale_pct)
    F = K.fold(W, a.model, t_logit, scale)
    X, y, lp, split, sid = d["X"], d["y"], d["lp"], d["split"], d["sid"]
    xs = (lp - t_logit) / scale
    print(f"[BFV] {C.TAG} | {a.model} | preset {a.preset} ({a.iters} sign iters) | split {a.split}: {len(y)} images", flush=True)

    name = f"{a.model}_{a.preset}_it{a.iters}_{a.split}_{len(y)}"
    t0 = time.time()
    if a.model == "cnn" and not a.per_patient:
        B = K.get_preset_slots(a.preset)
        batches = [X[i:i + B] for i in range(0, len(y), B)]
        with Pool(min(a.workers, len(batches)), initializer=init_worker, initargs=(a.model, a.preset, W, F, a.iters, False)) as p:
            outs = []
            for bi, out_b in enumerate(p.imap(decide_cnn_batch, batches)):
                outs.append(out_b)
                print(f"  batch {bi + 1}/{len(batches)} ({min((bi + 1) * B, len(y))}/{len(y)} images) | {(time.time() - t0) / 60:.1f} min", flush=True)
        out = np.concatenate(outs)
        done = len(y)
    else:
        cache = C.REPORT / f"cache_thr_{C.TAG}_{name}"
        cache.mkdir(exist_ok=True)
        done = 0
        with Pool(a.workers, initializer=init_worker, initargs=(a.model, a.preset, W, F, a.iters, True)) as p:
            for ci, s0 in enumerate(range(0, len(y), a.chunk)):
                f = cache / f"chunk_{ci:05d}.npy"
                if f.exists():
                    continue
                sl = slice(s0, s0 + a.chunk)
                np.save(f, np.array(p.map(decide_single, list(X[sl]), chunksize=2)))
                done += len(X[sl])
                print(f"  {min(s0 + a.chunk, len(y))}/{len(y)} | {(time.time() - t0) / 60:.1f} min", flush=True)
        out = np.concatenate([np.load(cache / f"chunk_{i:05d}.npy") for i in range(-(-len(y) // a.chunk))])
    dt = time.time() - t0

    cp, ce = xs >= 0, out >= 0

    def stats(m):
        return dict(
            n=int(m.sum()), class_flips=int((cp[m] != ce[m]).sum()),
            acc_plain=float((cp[m] == y[m]).mean()), acc_enc=float((ce[m] == y[m]).mean()),
            saturated_fraction=float((np.abs(out[m]) >= 0.9).mean()),
        )

    res = dict(
        scheme="BFV", tag=C.TAG, dataset=C.DATASET, model=a.model, preset=a.preset,
        split=a.split, sign_iters=a.iters, threshold_logit=t_logit, scale=scale,
        scale_pct=a.scale_pct, n_overflow=int((np.abs(xs) > 1.7).sum()),
        saturation_input=K.saturation_input(a.iters), workers=a.workers,
        sec_per_patient_wall=(dt / done if done else None), total_sec=dt,
        corr_out_vs_logit=float(np.corrcoef(out, lp)[0, 1]), **stats(np.ones(len(y), bool))
    )
    if a.split == "all":
        res["per_split"] = {k: stats(split == k) for k in ("train", "val", "test") if (split == k).any()}
    print(json.dumps(res, indent=2))
    json.dump(res, open(C.REPORT / f"thr_{C.TAG}_{name}.json", "w"), indent=2)
    pd.DataFrame(dict(idx=sid, split=split, y=y, x_plain=xs, out_enc=out)).to_csv(
        C.REPORT / f"thr_predictions_{C.TAG}_{name}.csv", index=False
    )


if __name__ == "__main__":
    main()
