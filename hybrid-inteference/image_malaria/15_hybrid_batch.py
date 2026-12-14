"""Step 15 (Contribution 3): HYBRID SIMD BATCHING (CKKS SIMD + TFHE PBS).
CKKS evaluates linear/CNN layers over B patients in feature-major SIMD slots;
if --decision or --tfhe-sigmoid is set, switches each slot to LWE and runs TFHE PBS.
  python 15_hybrid_batch.py --model cnn --preset standard --decision --workers 2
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


def init_worker(model, preset, W, F, decision, tfhe_sigmoid, bound):
    G.update(
        model=model, ctx=K.make_ctx(preset, galois=False), W=W, F=F,
        decision=decision, tfhe_sigmoid=tfhe_sigmoid,
        lwe_sk=K.make_lwe_key(seed=42), bound=bound, rng=np.random.default_rng(123)
    )


def score_batch(Xb):
    ctx, W, F, model = G["ctx"], G["W"], G["F"], G["model"]
    B = len(Xb)
    t0 = time.time()
    pix = [[ts.ckks_vector(ctx, Xb[:, r, c].tolist()) for c in range(C.IMG)] for r in range(C.IMG)]
    ct_bytes = len(pix[0][0].serialize()) * C.IMG * C.IMG
    t1 = time.time()

    if model == "lr":
        w = F["w"] if G["decision"] else W["w"]
        b = F["b"] if G["decision"] else W["b"]
        z = None
        for r in range(C.IMG):
            for c in range(C.IMG):
                term = pix[r][c] * w[r * C.IMG + c]
                z = term if z is None else z + term
        z = z + b
    else:
        fc = F["fc"] if G["decision"] else W["fc_w"]
        bias = F["bias"] if G["decision"] else W["bias"]
        S, Kk = C.STRIDE, C.KERNEL
        z = None
        for ch in range(W["channels"]):
            ker = W["conv_w"][ch]
            for a in range(C.SIDE):
                for b_ in range(C.SIDE):
                    s = None
                    for i in range(Kk):
                        for j in range(Kk):
                            term = pix[a * S + i][b_ * S + j] * ker[i][j]
                            s = term if s is None else s + term
                    v = (s + W["conv_b"][ch]).square() * fc[ch][a * C.SIDE + b_]
                    z = v if z is None else z + v
        z = z + bias
    t2 = time.time()

    t_sw = 0.0
    if G["decision"] or G["tfhe_sigmoid"]:
        ts0 = time.time()
        lwe_list = K.ckks_batch_to_lwe_list(z, B, G["lwe_sk"], bound=G["bound"], rng=G["rng"])
        pbs_fn = K.tfhe_pbs_sign if G["decision"] else K.tfhe_pbs_sigmoid
        pbs_out = [pbs_fn(ct, G["lwe_sk"], rng=G["rng"]) for ct in lwe_list]
        t_sw = time.time() - ts0
        td0 = time.time()
        out = np.array([K.lwe_decrypt_float(ct, G["lwe_sk"]) for ct in pbs_out])
        t_dec = time.time() - td0
        out_bytes = B * (len(G["lwe_sk"]) + 1) * 4
    else:
        td0 = time.time()
        out = np.array(z.decrypt())[:B]
        t_dec = time.time() - td0
        out_bytes = len(z.serialize())

    return out, dict(B=B, enc=t1 - t0, eval=t2 - t1, switch_pbs=t_sw, dec=t_dec,
                     ct_bytes=ct_bytes, out_bytes=out_bytes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cnn", choices=["cnn", "lr"])
    ap.add_argument("--preset", default="standard", choices=list(C.PRESETS))
    ap.add_argument("--decision", action="store_true")
    ap.add_argument("--tfhe-sigmoid", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--split", default="all", choices=["all", "train", "val", "test"])
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--batch", type=int, default=0)
    a = ap.parse_args()
    assert not (a.decision and a.tfhe_sigmoid), "Choose either --decision or --tfhe-sigmoid"

    W, d, t_logit, scale, zmax = K.load_eval(a.model, a.split, a.n, 100.0)
    F = K.fold(W, a.model, t_logit, scale)
    bound = 4.0 if a.decision else max(32.0, float(2.2 * zmax))
    X, y, lp, split, sid = d["X"], d["y"], d["lp"], d["split"], d["sid"]
    slots = C.PRESETS[a.preset]["poly"] // 2
    B = min(a.batch or slots, slots)
    batches = [X[i:i + B] for i in range(0, len(y), B)]
    print(f"[HYBRID] {C.TAG} | {a.model} | preset {a.preset} | split {a.split}: {len(y)} images | "
          f"{len(batches)} batches of <= {B} | decision={a.decision} | tfhe_sigmoid={a.tfhe_sigmoid}")

    t0 = time.time()
    with Pool(a.workers, initializer=init_worker, initargs=(a.model, a.preset, W, F, a.decision, a.tfhe_sigmoid, bound)) as p:
        outs = p.map(score_batch, batches, chunksize=1)
    dt = time.time() - t0
    out = np.concatenate([o[0] for o in outs])
    info = [o[1] for o in outs]
    tot = lambda k: float(sum(i[k] for i in info))

    res = dict(
        scheme="HYBRID_CKKS_TFHE", tag=C.TAG, dataset=C.DATASET, model=a.model,
        preset=a.preset, split=a.split, decision=a.decision, tfhe_sigmoid=a.tfhe_sigmoid,
        batch_size=B, n_batches=len(batches), workers=a.workers,
        total_sec_wall=dt, sec_per_patient_wall=dt / len(y),
        cpu_ms_per_patient_encrypt=1000 * tot("enc") / len(y),
        cpu_ms_per_patient_eval_ckks=1000 * tot("eval") / len(y),
        cpu_ms_per_patient_switch_pbs=1000 * tot("switch_pbs") / len(y),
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
        res.update(n_overflow=0, **stats(np.ones(len(y), bool)))
    else:
        ref = 1 / (1 + np.exp(-np.clip(lp, -30, 30))) if a.tfhe_sigmoid else lp
        ce = (out >= W["threshold"]) if a.tfhe_sigmoid else (out >= t_logit)
        def stats(m):
            return dict(
                n=int(m.sum()),
                auroc_plain=float(roc_auc_score(y[m], lp[m])) if len(np.unique(y[m])) > 1 else float("nan"),
                auroc_enc=float(roc_auc_score(y[m], out[m])) if len(np.unique(y[m])) > 1 else float("nan"),
                acc_plain=float((cp[m] == y[m]).mean()), acc_enc=float((ce[m] == y[m]).mean()),
                err_mean=float(np.abs(out[m] - ref[m]).mean()), err_max=float(np.abs(out[m] - ref[m]).max()),
                class_flips=int((cp[m] != ce[m]).sum()),
            )
        res.update(**stats(np.ones(len(y), bool)))
    if a.split == "all":
        res["per_split"] = {k: stats(split == k) for k in ("train", "val", "test") if (split == k).any()}

    suffix = "_dec" if a.decision else ("_tfhe_sig" if a.tfhe_sigmoid else "")
    name = f"{a.model}{suffix}_{a.preset}_{a.split}_{len(y)}"
    print(json.dumps(res, indent=2))
    json.dump(res, open(C.REPORT / f"batch_{C.TAG}_{name}.json", "w"), indent=2)
    pd.DataFrame(dict(idx=sid, split=split, y=y, plain_logit=lp, enc_out=out)).to_csv(
        C.REPORT / f"batch_predictions_{C.TAG}_{name}.csv", index=False
    )


if __name__ == "__main__":
    main()
