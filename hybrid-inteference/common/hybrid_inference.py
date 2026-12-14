"""
CKKS linear/convolutional forward passes for Hybrid (CKKS + TFHE) inference.
"""
import json
from pathlib import Path
import numpy as np
import tenseal as ts


def calibrate_im2col(ctx, img_h=28, img_w=28, kernel_h=7, kernel_w=7, stride=3, n_windows=64):
    side_h = (img_h - kernel_h) // stride + 1
    side_w = (img_w - kernel_w) // stride + 1
    expected_windows = side_h * side_w
    assert expected_windows == n_windows

    for seed in range(5):
        rng = np.random.RandomState(seed)
        img = rng.randn(img_h, img_w)
        ker = rng.randn(kernel_h, kernel_w)
        plain = np.array([
            (img[r * stride:r * stride + kernel_h, c * stride:c * stride + kernel_w] * ker).sum()
            for r in range(side_h) for c in range(side_w)
        ])
        enc, wn = ts.im2col_encoding(ctx, img.tolist(), kernel_w, kernel_h, stride)
        assert wn == n_windows
        for kt in (False, True):
            k_eval = ker.T if kt else ker
            dec = np.array(enc.conv2d_im2col(k_eval.tolist(), wn).decrypt())[:wn]
            perm = np.array([int(np.argmin(np.abs(dec - p))) for p in plain])
            if len(set(perm)) == wn and np.abs(dec[perm] - plain).max() < 5e-3:
                return perm, kt
    raise RuntimeError("Could not calibrate TenSEAL im2col window ordering.")


def im2col_cnn_init(ctx, conv_w, conv_b, fc_w, bias, img_h=28, img_w=28, kernel_h=7, kernel_w=7, stride=3, n_windows=64):
    perm, kt = calibrate_im2col(ctx, img_h, img_w, kernel_h, kernel_w, stride, n_windows)
    calibrated_ker = [(np.array(k).T if kt else np.array(k)).tolist() for k in conv_w]
    calibrated_fcs = []
    for row in fc_w:
        arr = np.array(row)
        out = np.empty_like(arr)
        out[perm] = arr
        calibrated_fcs.append(out.tolist())
    return {
        "ker": calibrated_ker, "conv_b": conv_b, "fc": calibrated_fcs, "bias": bias,
        "kernel_h": kernel_h, "kernel_w": kernel_w, "stride": stride, "n_windows": n_windows
    }


def im2col_cnn_forward(ctx, state, x_image, static_vec=None, static_w=None):
    kw, kh = state["kernel_w"], state["kernel_h"]
    enc_x, wn = ts.im2col_encoding(ctx, x_image.tolist(), kw, kh, state["stride"])
    assert wn == state["n_windows"]
    acc = None
    for c in range(len(state["ker"])):
        y = enc_x.conv2d_im2col(state["ker"][c], wn) + state["conv_b"][c]
        y = y.square().dot(state["fc"][c])
        acc = y if acc is None else acc + y
    if static_vec is not None and static_w is not None:
        enc_s = ts.ckks_vector(ctx, static_vec.tolist())
        acc = acc + enc_s.dot(static_w)
    return acc + state["bias"]


def ckks_lr_forward(ctx, w, b, x_vec):
    enc_x = ts.ckks_vector(ctx, np.asarray(x_vec).reshape(-1).tolist())
    return enc_x.dot(w) + b


def fold_threshold(W_or_w, model_or_b=None, t_logit=0.0, scale=1.0, fc_w=None, bias=None, is_lr=False):
    if isinstance(W_or_w, dict):
        W = W_or_w
        model = str(model_or_b) if model_or_b is not None else ("lr" if "w" in W else "cnn")
        if model == "lr":
            return dict(w=[float(v / scale) for v in W["w"]], b=float((W["b"] - t_logit) / scale))
        return dict(fc=[[float(v / scale) for v in row] for row in W["fc_w"]], bias=float((W["bias"] - t_logit) / scale))
    if is_lr:
        return {"w": [float(v / scale) for v in W_or_w], "b": float((model_or_b - t_logit) / scale)}
    return {"fc": [[float(v / scale) for v in row] for row in fc_w], "bias": float((bias - t_logit) / scale)}


def load_eval_data(models_dir, tag, model, split="all", n=0, scale_pct=100.0):
    models_path = Path(models_dir)
    W = json.load(open(models_path / f"{model}_{tag}.json"))
    t = np.load(models_path / f"eval_{tag}.npz", allow_pickle=True)
    X, y, sp, sid, lp = t["X"], t["y"], t["split"], t["sid"], t[f"logit_{model}"]
    thr = W["threshold"]
    t_logit = float(np.log(thr / (1 - thr)))
    dev = np.abs(lp[sp == "train"] - t_logit)
    scale = float(1.05 * (dev.max() if scale_pct >= 100 else np.percentile(dev, scale_pct)))
    zmax = float(1.05 * np.abs(lp[sp == "train"]).max())
    idx = np.arange(len(y)) if split == "all" else np.where(sp == split)[0]
    if n:
        idx = np.sort(np.random.RandomState(0).permutation(idx)[:n])
    return W, dict(X=X[idx], y=y[idx], lp=lp[idx], split=sp[idx], sid=sid[idx]), t_logit, scale, zmax
