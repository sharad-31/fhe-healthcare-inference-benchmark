"""Step 12: Hybrid (CKKS + TFHE PBS) inference on NIH Malaria (patient by patient).
  python 12_hybrid_inference.py --model cnn --preset precise --workers 4
  python 12_hybrid_inference.py --model lr --tfhe-sigmoid --preset standard --workers 4
"""
import argparse
import json
import time
from multiprocessing import Pool
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import config as C
import common as K

G = {}


def init_worker(model, preset, W, tfhe_sigmoid, bound):
    ctx = K.make_ctx(preset, galois=True)
    lwe_sk = K.make_lwe_key(seed=42)
    G.update(model=model, ctx=ctx, W=W, tfhe_sigmoid=tfhe_sigmoid,
             lwe_sk=lwe_sk, bound=bound, rng=np.random.default_rng(123))
    if model == "cnn":
        G["st"] = K.cnn_init(ctx, W)


def infer(x):
    ctx, W = G["ctx"], G["W"]
    if G["model"] == "cnn":
        z = K.cnn_forward(ctx, G["st"], x)
    else:
        z = K.lr_forward(ctx, W["w"], W["b"], x)

    if G["tfhe_sigmoid"]:
        lwe_ct = K.ckks_to_lwe(z, G["lwe_sk"], bound=G["bound"], rng=G["rng"])
        prob_lwe = K.tfhe_pbs_sigmoid(lwe_ct, G["lwe_sk"], rng=G["rng"])
        return K.lwe_decrypt_float(prob_lwe, G["lwe_sk"])
    return float(z.decrypt()[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cnn", choices=["cnn", "lr"])
    ap.add_argument("--preset", default="standard", choices=list(C.PRESETS))
    ap.add_argument("--tfhe-sigmoid", action="store_true", help="Evaluate exact sigmoid via CKKS->TFHE PBS")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--split", default="all", choices=["all", "train", "val", "test"])
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=2000)
    a = ap.parse_args()

    W, d, t_logit, scale, zmax = K.load_eval(a.model, a.split, a.n)
    bound = max(32.0, float(2.2 * zmax))
    X, y, lp, split, sid = d["X"], d["y"], d["lp"], d["split"], d["sid"]
    print(f"[HYBRID] {C.TAG} | {a.model} | tfhe_sigmoid={a.tfhe_sigmoid} | preset {a.preset} | split {a.split}: {len(y)} images")

    name = f"{a.model}{'_tfhe_sig' if a.tfhe_sigmoid else ''}_{a.preset}_{a.split}_{len(y)}"
    cache = C.REPORT / f"cache_{C.TAG}_{name}"
    cache.mkdir(exist_ok=True)
    t0 = time.time()
    done = 0
    with Pool(a.workers, initializer=init_worker, initargs=(a.model, a.preset, W, a.tfhe_sigmoid, bound)) as p:
        for ci, s0 in enumerate(range(0, len(y), a.chunk)):
            f = cache / f"chunk_{ci:05d}.npy"
            if f.exists():
                continue
            sl = slice(s0, s0 + a.chunk)
            np.save(f, np.array(p.map(infer, list(X[sl]), chunksize=4)))
            done += len(X[sl])
            print(f"  {min(s0 + a.chunk, len(y))}/{len(y)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    dt = time.time() - t0
    out = np.concatenate([np.load(cache / f"chunk_{i:05d}.npy") for i in range(-(-len(y) // a.chunk))])

    cls_plain = lp >= t_logit
    if a.tfhe_sigmoid:
        thr = W["threshold"]
        ref = 1 / (1 + np.exp(-np.clip(lp, -30, 30)))
        cls_enc = out >= thr
    else:
        ref = lp
        cls_enc = out >= t_logit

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
        )

    res = dict(
        scheme="HYBRID_CKKS_TFHE", tag=C.TAG, dataset=C.DATASET, model=a.model,
        tfhe_sigmoid=a.tfhe_sigmoid, preset=a.preset, split=a.split,
        sec_per_patient_wall=(dt / done if done else None), total_sec=dt,
        workers=a.workers, **stats(np.ones(len(y), bool))
    )
    if a.split == "all":
        res["per_split"] = {k: stats(split == k) for k in ("train", "val", "test") if (split == k).any()}
    print(json.dumps(res, indent=2))
    json.dump(res, open(C.REPORT / f"hybrid_{C.TAG}_{name}.json", "w"), indent=2)
    pd.DataFrame(dict(idx=sid, split=split, y=y, plain_logit=lp, enc_out=out)).to_csv(
        C.REPORT / f"predictions_{C.TAG}_{name}.csv", index=False
    )


if __name__ == "__main__":
    main()
