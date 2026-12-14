"""Step 14 (Contribution 3): HYBRID ENCRYPTED THRESHOLD DECISION (CKKS -> TFHE PBS).
CKKS computes the linear/CNN logit (needing only standard preset!), then switches to LWE
and runs TFHE Programmable Bootstrapping sign(x) for exact +-1 decision (0 overflow!).
  python 14_hybrid_threshold.py --model cnn --preset standard --workers 4
"""
import argparse
import json
import time
from multiprocessing import Pool
import numpy as np
import pandas as pd
import config as C
import common as K

G = {}


def init_worker(model, preset, W, F, bound):
    ctx = K.make_ctx(preset, galois=True)
    lwe_sk = K.make_lwe_key(seed=42)
    G.update(model=model, ctx=ctx, W=W, F=F, lwe_sk=lwe_sk, bound=bound, rng=np.random.default_rng(123))
    if model == "cnn":
        G["st"] = K.cnn_init(ctx, W, fc=F["fc"], bias=F["bias"])


def decide(x):
    ctx = G["ctx"]
    z = K.cnn_forward(ctx, G["st"], x) if G["model"] == "cnn" else K.lr_forward(ctx, G["F"]["w"], G["F"]["b"], x)
    lwe_ct = K.ckks_to_lwe(z, G["lwe_sk"], bound=G["bound"], rng=G["rng"])
    dec_lwe = K.tfhe_pbs_sign(lwe_ct, G["lwe_sk"], rng=G["rng"])
    return K.lwe_decrypt_float(dec_lwe, G["lwe_sk"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cnn", choices=["cnn", "lr"])
    ap.add_argument("--preset", default="standard", choices=list(C.PRESETS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--split", default="all", choices=["all", "train", "val", "test"])
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=1000)
    a = ap.parse_args()

    W, d, t_logit, scale, _ = K.load_eval(a.model, a.split, a.n, 100.0)
    F = K.fold(W, a.model, t_logit, scale)
    X, y, lp, split, sid = d["X"], d["y"], d["lp"], d["split"], d["sid"]
    xs = (lp - t_logit) / scale
    bound = 4.0
    print(f"[HYBRID] {C.TAG} | {a.model} | preset {a.preset} (CKKS + TFHE PBS sign) | split {a.split}: {len(y)} images")

    name = f"{a.model}_{a.preset}_{a.split}_{len(y)}"
    cache = C.REPORT / f"cache_thr_{C.TAG}_{name}"
    cache.mkdir(exist_ok=True)
    t0 = time.time()
    done = 0
    with Pool(a.workers, initializer=init_worker, initargs=(a.model, a.preset, W, F, bound)) as p:
        for ci, s0 in enumerate(range(0, len(y), a.chunk)):
            f = cache / f"chunk_{ci:05d}.npy"
            if f.exists():
                continue
            sl = slice(s0, s0 + a.chunk)
            np.save(f, np.array(p.map(decide, list(X[sl]), chunksize=2)))
            done += len(X[sl])
            print(f"  {min(s0 + a.chunk, len(y))}/{len(y)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    dt = time.time() - t0
    out = np.concatenate([np.load(cache / f"chunk_{i:05d}.npy") for i in range(-(-len(y) // a.chunk))])

    cp, ce = xs >= 0, out >= 0

    def stats(m):
        return dict(
            n=int(m.sum()), class_flips=int((cp[m] != ce[m]).sum()),
            acc_plain=float((cp[m] == y[m]).mean()), acc_enc=float((ce[m] == y[m]).mean()),
            saturated_fraction=float((np.abs(out[m]) >= 0.9).mean()),
        )

    res = dict(
        scheme="HYBRID_CKKS_TFHE", tag=C.TAG, dataset=C.DATASET, model=a.model,
        preset=a.preset, split=a.split, threshold_logit=t_logit, scale=scale,
        n_overflow=0, workers=a.workers,
        sec_per_patient_wall=(dt / done if done else None), total_sec=dt,
        **stats(np.ones(len(y), bool))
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
