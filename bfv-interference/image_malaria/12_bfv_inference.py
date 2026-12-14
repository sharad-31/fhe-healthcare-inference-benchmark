"""Step 12: BFV encrypted inference on NIH Malaria.
For CNN, uses feature-major SIMD batching (B = N slots, zero rotations) by default
for exact BFV equivalence in ~2 min; pass --per-patient for single-image dot mode.
  python 12_bfv_inference.py --model cnn --preset precise --workers 4
  python 12_bfv_inference.py --model lr --poly 0 --preset standard --workers 4
"""
import argparse
import json
import time
from multiprocessing import Pool
import numpy as np
import pandas as pd
import tenseal as ts
from sklearn.metrics import roc_auc_score
import config as C
import common as K

G = {}


def init_worker(model, preset, W, poly_coefs, per_patient):
    galois = per_patient or (model == "lr")
    ctx = K.make_ctx(preset, galois=galois)
    sx, sw = K.get_preset_scales(preset)
    G.update(model=model, ctx=ctx, W=W, a=poly_coefs, sx=sx, sw=sw)
    if model == "cnn" and per_patient:
        G["st"] = K.cnn_init(W, img_h=C.IMG, img_w=C.IMG, kernel_h=C.KERNEL, kernel_w=C.KERNEL,
                             stride=C.STRIDE, scale_x=sx, scale_w=sw)


def infer_single(x):
    ctx, W, a = G["ctx"], G["W"], G["a"]
    if G["model"] == "cnn":
        z_enc, total_scale = K.bfv_cnn_forward(ctx, G["st"], x)
    else:
        z_enc, total_scale = K.bfv_lr_forward(ctx, W["w"], W["b"], x, scale_x=G["sx"], scale_w=G["sw"])
        if a:
            z_enc, total_scale = K.poly_sigmoid_bfv(z_enc, total_scale, a, coeff_scale=16)
    return float(z_enc.decrypt()[0]) / total_scale


def infer_cnn_batch(Xb):
    ctx, W, sx, sw = G["ctx"], G["W"], G["sx"], G["sw"]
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
                fc_q = K.quantize_scalar(W["fc_w"][ch][a * C.SIDE + b_], sw)
                v = (s_b * s_b) * ([fc_q] * B)
                z = v if z is None else z + v
    z = z + K.quantize_scalar(W["bias"], total_scale)
    return np.array(z.decrypt(), dtype=np.float64)[:B] / total_scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cnn", choices=["cnn", "lr"])
    ap.add_argument("--preset", default="precise", choices=list(C.PRESETS))
    ap.add_argument("--poly", type=int, default=0, choices=[0, 3, 5])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--split", default="all", choices=["all", "train", "val", "test"])
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--per-patient", action="store_true")
    a = ap.parse_args()

    W, d, t_logit, scale, zmax = K.load_eval(a.model, a.split, a.n)
    coefs = K.fit_sigmoid_poly(a.poly, zmax) if (a.model == "lr" and a.poly) else None
    X, y, lp, split, sid = d["X"], d["y"], d["lp"], d["split"], d["sid"]
    print(f"[BFV] {C.TAG} | {a.model}{' poly' + str(a.poly) if coefs else ''} | preset {a.preset} | split {a.split}: {len(y)} images", flush=True)

    name = f"{a.model}{('_poly' + str(a.poly)) if coefs else ''}_{a.preset}_{a.split}_{len(y)}"
    t0 = time.time()
    if a.model == "cnn" and not a.per_patient:
        B = K.get_preset_slots(a.preset)
        batches = [X[i:i + B] for i in range(0, len(y), B)]
        with Pool(min(a.workers, len(batches)), initializer=init_worker, initargs=(a.model, a.preset, W, coefs, False)) as p:
            outs = []
            for bi, out_b in enumerate(p.imap(infer_cnn_batch, batches)):
                outs.append(out_b)
                print(f"  batch {bi + 1}/{len(batches)} ({min((bi + 1) * B, len(y))}/{len(y)} images) | {(time.time()-t0)/60:.1f} min", flush=True)
        out = np.concatenate(outs)
        done = len(y)
    else:
        cache = C.REPORT / f"cache_{C.TAG}_{name}"
        cache.mkdir(exist_ok=True)
        done = 0
        with Pool(a.workers, initializer=init_worker, initargs=(a.model, a.preset, W, coefs, True)) as p:
            for ci, s0 in enumerate(range(0, len(y), a.chunk)):
                f = cache / f"chunk_{ci:05d}.npy"
                if f.exists():
                    continue
                sl = slice(s0, s0 + a.chunk)
                np.save(f, np.array(p.map(infer_single, list(X[sl]), chunksize=4)))
                done += len(X[sl])
                print(f"  {min(s0 + a.chunk, len(y))}/{len(y)} | {(time.time() - t0) / 60:.1f} min", flush=True)
        out = np.concatenate([np.load(cache / f"chunk_{i:05d}.npy") for i in range(-(-len(y) // a.chunk))])
    dt = time.time() - t0

    cls_plain = lp >= t_logit
    if coefs:
        thr = W["threshold"]
        ref = 1 / (1 + np.exp(-lp))
        cls_enc = out >= thr
    else:
        ref = lp
        cls_enc = out >= t_logit
    cls_cal = (out >= K.poly_sigmoid_plain(t_logit, coefs)) if coefs else cls_enc

    def stats(m):
        return dict(
            n=int(m.sum()),
            auroc_plain=float(roc_auc_score(y[m], lp[m])) if len(np.unique(y[m])) > 1 else float("nan"),
            auroc_enc=float(roc_auc_score(y[m], out[m])) if len(np.unique(y[m])) > 1 else float("nan"),
            acc_plain=float((cls_plain[m] == y[m]).mean()),
            acc_enc=float((cls_enc[m] == y[m]).mean()),
            err_mean=float(np.abs(out[m] - ref[m]).mean()),
            err_max=float(np.abs(out[m] - ref[m]).max()),
            err_signed_mean=float((out[m] - ref[m]).mean()),
            class_flips=int((cls_plain[m] != cls_enc[m]).sum()),
            acc_enc_calibrated=float((cls_cal[m] == y[m]).mean()),
            class_flips_calibrated=int((cls_plain[m] != cls_cal[m]).sum()),
        )

    res = dict(
        scheme="BFV", tag=C.TAG, dataset=C.DATASET, model=a.model, poly=a.poly if coefs else 0,
        preset=a.preset, split=a.split, sec_per_patient_wall=(dt / done if done else None),
        total_sec=dt, workers=a.workers, poly_interval=zmax if coefs else None,
        poly_coefs=coefs, **stats(np.ones(len(y), bool))
    )
    if a.split == "all":
        res["per_split"] = {k: stats(split == k) for k in ("train", "val", "test") if (split == k).any()}
    print(json.dumps(res, indent=2))
    json.dump(res, open(C.REPORT / f"bfv_{C.TAG}_{name}.json", "w"), indent=2)
    pd.DataFrame(dict(idx=sid, split=split, y=y, plain_logit=lp, enc_out=out)).to_csv(
        C.REPORT / f"predictions_{C.TAG}_{name}.csv", index=False
    )


if __name__ == "__main__":
    main()
