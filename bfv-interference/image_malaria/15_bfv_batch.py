"""Step 15 (Contribution 3): BFV SIMD BATCHING (LR or CNN).
One ciphertext holds ONE pixel of B patients (feature-major layout), B up to N slots (8192 / 16384).
No rotations, no Galois keys, every pixel encrypted once and shared by all sliding windows.
  python 15_bfv_batch.py --model cnn --preset standard --workers 2
  python 15_bfv_batch.py --model lr --preset standard --workers 2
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


def init_worker(model, preset, W, F, decision, iters, coefs):
    sx, sw = K.get_preset_scales(preset)
    if decision:
        sx, sw = (16, 16) if model == "lr" else (8, 8)
    G.update(model=model, ctx=K.make_ctx(preset, galois=False), W=W, F=F,
             decision=decision, iters=iters, a=coefs, sx=sx, sw=sw)


def score_batch(Xb):
    ctx, W, F, model = G["ctx"], G["W"], G["F"], G["model"]
    sx, sw = G["sx"], G["sw"]
    B = len(Xb)
    t0 = time.time()
    pix = [[ts.bfv_vector(ctx, K.quantize_array(Xb[:, r, c], sx)) for c in range(C.IMG)] for r in range(C.IMG)]
    ct_bytes = len(pix[0][0].serialize()) * C.IMG * C.IMG
    t1 = time.time()

    if model == "lr":
        w = F["w"] if G["decision"] else W["w"]
        b = F["b"] if G["decision"] else W["b"]
        z = None
        for r in range(C.IMG):
            for c in range(C.IMG):
                wq = K.quantize_scalar(w[r * C.IMG + c], sw)
                term = pix[r][c] * ([wq] * B)
                z = term if z is None else z + term
        total_scale = float(sx * sw)
        z = z + K.quantize_scalar(b, total_scale)
        if G["a"]:
            z, total_scale = K.poly_sigmoid_bfv(z, total_scale, G["a"], coeff_scale=64)
    else:
        fc = F["fc"] if G["decision"] else W["fc_w"]
        bias = F["bias"] if G["decision"] else W["bias"]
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
                    fc_q = K.quantize_scalar(fc[ch][a * C.SIDE + b_], sw)
                    v = (s_b * s_b) * ([fc_q] * B)
                    z = v if z is None else z + v
        z = z + K.quantize_scalar(bias, total_scale)

    if G["decision"]:
        z, total_scale = K.sign_poly_bfv(z, total_scale, G["iters"])

    t2 = time.time()
    out = np.array(z.decrypt(), dtype=np.float64)[:B] / total_scale
    t3 = time.time()
    return out, dict(B=B, enc=t1 - t0, eval=t2 - t1, dec=t3 - t2,
                     ct_bytes=ct_bytes, out_bytes=len(z.serialize()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cnn", choices=["cnn", "lr"])
    ap.add_argument("--preset", default="standard", choices=list(C.PRESETS))
    ap.add_argument("--poly", type=int, default=0, choices=[0, 3, 5])
    ap.add_argument("--decision", action="store_true")
    ap.add_argument("--iters", type=int, default=1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--split", default="all", choices=["all", "train", "val", "test"])
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--scale-pct", type=float, default=100.0)
    a = ap.parse_args()

    W, d, t_logit, scale, zmax = K.load_eval(a.model, a.split, a.n, a.scale_pct)
    coefs = K.fit_sigmoid_poly(a.poly, zmax) if (a.model == "lr" and a.poly) else None
    F = K.fold(W, a.model, t_logit, scale)
    X, y, lp, split, sid = d["X"], d["y"], d["lp"], d["split"], d["sid"]
    slots = C.PRESETS[a.preset]["poly"]  # BFV has N full slots (2x CKKS)
    B = min(a.batch or slots, slots)
    batches = [X[i:i + B] for i in range(0, len(y), B)]
    print(f"[BFV] {C.TAG} | {a.model} | preset {a.preset} | split {a.split}: {len(y)} images | "
          f"{len(batches)} batches of <= {B} | decision: {a.decision}")

    t0 = time.time()
    with Pool(a.workers, initializer=init_worker, initargs=(a.model, a.preset, W, F, a.decision, a.iters, coefs)) as p:
        outs = p.map(score_batch, batches, chunksize=1)
    dt = time.time() - t0
    out = np.concatenate([o[0] for o in outs])
    info = [o[1] for o in outs]
    tot = lambda k: float(sum(i[k] for i in info))

    res = dict(
        scheme="BFV", tag=C.TAG, dataset=C.DATASET, model=a.model, poly=a.poly,
        preset=a.preset, split=a.split, decision=a.decision, batch_size=B,
        n_batches=len(batches), workers=a.workers, total_sec_wall=dt,
        sec_per_patient_wall=dt / len(y),
        cpu_ms_per_patient_encrypt=1000 * tot("enc") / len(y),
        cpu_ms_per_patient_eval=1000 * tot("eval") / len(y),
        upload_ciphertexts_per_batch=C.IMG * C.IMG,
        upload_MB_per_patient=tot("ct_bytes") / 1e6 / len(y),
        download_MB_per_patient=tot("out_bytes") / 1e6 / len(y),
    )
    cp = lp >= t_logit
    if a.decision:
        xs = (lp - t_logit) / scale
        ce = out >= 0
        def stats(m):
            return dict(n=int(m.sum()), class_flips=int((cp[m] != ce[m]).sum()),
                        acc_plain=float((cp[m] == y[m]).mean()), acc_enc=float((ce[m] == y[m]).mean()),
                        saturated_fraction=float((np.abs(out[m]) >= 0.9).mean()))
        res.update(scale=scale, scale_pct=a.scale_pct, n_overflow=int((np.abs(xs) > 1.7).sum()),
                   sign_iters=a.iters, saturation_input=K.saturation_input(a.iters),
                   corr_out_vs_logit=float(np.corrcoef(out, lp)[0, 1]), **stats(np.ones(len(y), bool)))
    else:
        ref = 1 / (1 + np.exp(-lp)) if coefs else lp
        ce = (out >= W["threshold"]) if coefs else (out >= t_logit)
        def stats(m):
            return dict(
                n=int(m.sum()),
                auroc_plain=float(roc_auc_score(y[m], lp[m])) if len(np.unique(y[m])) > 1 else float("nan"),
                auroc_enc=float(roc_auc_score(y[m], out[m])) if len(np.unique(y[m])) > 1 else float("nan"),
                acc_plain=float((cp[m] == y[m]).mean()), acc_enc=float((ce[m] == y[m]).mean()),
                err_mean=float(np.abs(out[m] - ref[m]).mean()), err_max=float(np.abs(out[m] - ref[m]).max()),
                err_signed_mean=float((out[m] - ref[m]).mean()), class_flips=int((cp[m] != ce[m]).sum()),
            )
        res.update(**stats(np.ones(len(y), bool)))
    if a.split == "all":
        res["per_split"] = {k: stats(split == k) for k in ("train", "val", "test") if (split == k).any()}

    name = f"{a.model}{('_poly' + str(a.poly)) if coefs else ''}{('_dec' if a.decision else '')}_{a.preset}_{a.split}_{len(y)}"
    print(json.dumps(res, indent=2))
    json.dump(res, open(C.REPORT / f"batch_{C.TAG}_{name}.json", "w"), indent=2)
    pd.DataFrame(dict(idx=sid, split=split, y=y, plain_logit=lp, enc_out=out)).to_csv(
        C.REPORT / f"batch_predictions_{C.TAG}_{name}.csv", index=False
    )


if __name__ == "__main__":
    main()
