"""
Encrypted inference procedures using BFV exact-integer homomorphic encryption (TenSEAL).
Floats are quantized to fixed-point integers before encryption, and the final integer
output is dequantized on the client after decryption.
"""
import json
from pathlib import Path
import numpy as np
import tenseal as ts


def quantize_array(arr, scale):
    """Quantizes a float array to Python ints using fixed-point scale."""
    return np.round(np.asarray(arr, dtype=np.float64) * scale).astype(np.int64).tolist()


def quantize_scalar(val, scale):
    """Quantizes a scalar float to a Python int."""
    return int(round(float(val) * scale))


def bfv_lr_forward(ctx, w, b, x_vec, scale_x=64, scale_w=64):
    """
    Evaluates linear/logistic regression under BFV:
    z_int = (x_q · w_q) + b_q, where total scale = scale_x * scale_w.
    """
    xq = quantize_array(np.asarray(x_vec).reshape(-1), scale_x)
    wq = quantize_array(w, scale_w)
    bq = quantize_scalar(b, scale_x * scale_w)
    enc_x = ts.bfv_vector(ctx, xq)
    return enc_x.dot(wq) + bq, float(scale_x * scale_w)


def bfv_cnn_init(W, fc=None, bias=None, img_h=28, img_w=28, kernel_h=7, kernel_w=7, stride=3,
                 scale_x=64, scale_w=64, static_w=None):
    """
    Pre-quantizes CNN weights for BFV evaluation.
    Conv output scale = scale_x * scale_w.
    After square activation: (scale_x * scale_w)^2.
    After FC readout (scaled by scale_w): total_scale = (scale_x * scale_w)^2 * scale_w.
    """
    conv_w = W.get("conv_w", W.get("ker"))
    conv_b = W["conv_b"]
    fc_w = fc if fc is not None else W.get("fc_w", W.get("fc"))
    final_bias = W.get("bias") if bias is None else bias

    s_conv = scale_x * scale_w
    s_sq = s_conv * s_conv
    s_total = s_sq * scale_w

    side_h = (img_h - kernel_h) // stride + 1
    side_w = (img_w - kernel_w) // stride + 1
    n_windows = side_h * side_w

    ker_q = [np.round(np.asarray(k, dtype=np.float64) * scale_w).astype(np.int64).reshape(-1).tolist() for k in conv_w]
    conv_b_q = [quantize_scalar(b_val, s_conv) for b_val in conv_b]
    fc_q = [quantize_array(row, scale_w) for row in fc_w]
    bias_q = quantize_scalar(final_bias, s_total)

    # Static branch (for MIMIC hybrid CNN): enc_s has scale_x, so static_w_q uses s_total // scale_x
    static_w_q = None
    if static_w is not None:
        s_static_w = s_total // scale_x
        static_w_q = quantize_array(static_w, s_static_w)

    return {
        "ker_q": ker_q,
        "conv_b_q": conv_b_q,
        "fc_q": fc_q,
        "bias_q": bias_q,
        "static_w_q": static_w_q,
        "img_h": img_h,
        "img_w": img_w,
        "kernel_h": kernel_h,
        "kernel_w": kernel_w,
        "stride": stride,
        "side_h": side_h,
        "side_w": side_w,
        "n_windows": n_windows,
        "scale_x": scale_x,
        "scale_w": scale_w,
        "total_scale": float(s_total),
    }


def extract_im2col_patches(x_image, kernel_h, kernel_w, stride):
    """Extracts flattened sliding-window patches (n_windows, kernel_h * kernel_w)."""
    img = np.asarray(x_image, dtype=np.float64)
    H, W = img.shape
    side_h = (H - kernel_h) // stride + 1
    side_w = (W - kernel_w) // stride + 1
    patches = []
    for r in range(side_h):
        for c in range(side_w):
            patches.append(img[r * stride:r * stride + kernel_h, c * stride:c * stride + kernel_w].reshape(-1))
    return np.array(patches)


def bfv_cnn_forward(ctx, state, x_image, static_vec=None):
    """
    Evaluates depth-3 square-activation CNN under BFV.
    Packs all windows of the image into patch ciphertexts (or a single flattened vector per window)
    and computes exact integer conv -> square (y * y) -> FC dot -> + static + bias.
    """
    patches = extract_im2col_patches(x_image, state["kernel_h"], state["kernel_w"], state["stride"])
    sx = state["scale_x"]
    enc_patches = [ts.bfv_vector(ctx, quantize_array(p, sx)) for p in patches]

    acc = None
    for c in range(len(state["ker_q"])):
        k_q = state["ker_q"][c]
        cb_q = state["conv_b_q"][c]
        fc_q = state["fc_q"][c]
        for w_idx, enc_p in enumerate(enc_patches):
            y = enc_p.dot(k_q) + cb_q
            y_sq = y * y
            term = y_sq * [fc_q[w_idx]]
            acc = term if acc is None else acc + term

    if static_vec is not None and state["static_w_q"] is not None:
        enc_s = ts.bfv_vector(ctx, quantize_array(static_vec, sx))
        acc = acc + enc_s.dot(state["static_w_q"])

    return acc + state["bias_q"], state["total_scale"]


def fit_sigmoid_poly(deg, B):
    """Fits least-squares odd polynomial approximation to logistic sigmoid on [-B, B]."""
    u = np.linspace(-1, 1, 4001)
    A = np.stack([u ** p for p in range(1, deg + 1, 2)], axis=1)
    target = 1.0 / (1.0 + np.exp(-B * u)) - 0.5
    c, *_ = np.linalg.lstsq(A, target, rcond=None)
    return [float(c[i] / (B ** p)) for i, p in enumerate(range(1, deg + 1, 2))]


def poly_sigmoid_plain(z, coeffs):
    return 0.5 + sum(ai * (z ** (2 * i + 1)) for i, ai in enumerate(coeffs))


def poly_sigmoid_bfv(z_enc, z_scale, coeffs, coeff_scale=16):
    """
    Evaluates odd polynomial sigmoid in BFV fixed-point integers:
    deg 3: sigma(z) ~ 0.5 + a1*z + a3*z^3 (total scale = coeff_scale * z_scale^3)
    deg 5: sigma(z) ~ 0.5 + a1*z + a3*z^3 + a5*z^5 (total scale = coeff_scale * z_scale^5)
    """
    s1 = int(round(z_scale))
    s2 = s1 * s1
    n = z_enc.size()
    z2 = z_enc * z_enc
    z3 = z2 * z_enc

    if len(coeffs) == 2:
        c1_q = quantize_scalar(coeffs[0], coeff_scale * s2)
        c3_q = quantize_scalar(coeffs[1], coeff_scale)
        t = z_enc * ([c1_q] * n) + z3 * ([c3_q] * n)
        total_scale = float(coeff_scale * (s1 ** 3))
    elif len(coeffs) == 3:
        s4 = s2 * s2
        c1_q = quantize_scalar(coeffs[0], coeff_scale * s4)
        c3_q = quantize_scalar(coeffs[1], coeff_scale * s2)
        c5_q = quantize_scalar(coeffs[2], coeff_scale)
        z5 = z3 * z2
        t = z_enc * ([c1_q] * n) + z3 * ([c3_q] * n) + z5 * ([c5_q] * n)
        total_scale = float(coeff_scale * (s1 ** 5))
    else:
        raise ValueError(f"Unsupported poly_sigmoid_bfv degree with {len(coeffs)} coeffs")

    bias_q = quantize_scalar(0.5, total_scale)
    return t + bias_q, total_scale


def fold_threshold(W_or_w, model_or_b=None, t_logit=0.0, scale=1.0, fc_w=None, bias=None, is_lr=False):
    """Folds decision threshold (logit - t)/scale into the last linear layer weights."""
    if isinstance(W_or_w, dict):
        W = W_or_w
        model = str(model_or_b) if model_or_b is not None else ("lr" if "w" in W else "cnn")
        if model == "lr":
            return dict(w=[float(v / scale) for v in W["w"]], b=float((W["b"] - t_logit) / scale))
        return dict(fc=[[float(v / scale) for v in row] for row in W["fc_w"]], bias=float((W["bias"] - t_logit) / scale))
    if is_lr:
        return {"w": [float(v / scale) for v in W_or_w], "b": float((model_or_b - t_logit) / scale)}
    return {"fc": [[float(v / scale) for v in row] for row in fc_w], "bias": float((bias - t_logit) / scale)}


def sign_poly_plain(x, iters):
    for _ in range(iters):
        x = 1.5 * x - 0.5 * (x ** 3)
    return x


def sign_poly_bfv(x_enc, x_scale, iters=1):
    """
    Evaluates f(x) = 1.5x - 0.5x^3 in BFV fixed-point integers:
    2 * x_next_scaled = 3 * (S^2) * x_q - x_q^3  (total scale = 2 * S^3)
    """
    cur = x_enc
    n = x_enc.size()
    s = int(round(x_scale))
    for _ in range(iters):
        c1 = 3 * s * s
        cur_sq = cur * cur
        cur_cu = cur_sq * cur
        cur = cur * ([c1] * n) - cur_cu
        s = 2 * (s ** 3)
    return cur, float(s)


def saturation_input(iters, level=0.9):
    xs = np.linspace(1e-4, 1.0, 100000)
    return float(xs[np.argmax(sign_poly_plain(xs, iters) >= level)])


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
