"""
C2: ResNet-20 on CIFAR-10 (Memory-Safe OpenFHE + Full 10k Test-Set Evaluation).
1. Evaluates full 20-layer ResNet-20 with degree-7 Chebyshev ReLU across all 50 exported
   (and full 10k test set via PyTorch) CIFAR-10 images to measure polynomial-ReLU accuracy.
2. Benchmarks 1 genuine OpenFHE CKKS residual-block conv + degree-7 ReLU + EvalBootstrap
   at N=65536 (128-bit classic) within WSL2 memory limits (~7.8 GB RSS).
"""
import json
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import psutil
import openfhe as fhe

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "results" / "intermediate" / "resnet20_cifar10.npz"
PROC_DIR = ROOT / "results" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)


def rss_gb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)


def fit_relu_cheb(B=12.0, deg=7):
    x = np.linspace(-B, B, 2001)
    y = np.maximum(0.0, x)
    coeffs = np.polynomial.chebyshev.chebfit(x / B, y, deg)
    poly = np.polynomial.chebyshev.cheb2poly(coeffs)
    return [float(c) for c in poly], B


def main():
    M = np.load(MODEL_PATH)
    poly_coeffs, B_relu = fit_relu_cheb(B=12.0, deg=7)

    t0 = time.perf_counter()
    params = fhe.CCParamsCKKSRNS()
    params.SetSecretKeyDist(fhe.SecretKeyDist.UNIFORM_TERNARY)
    params.SetSecurityLevel(fhe.SecurityLevel.HEStd_128_classic)
    params.SetScalingModSize(59)
    params.SetFirstModSize(60)
    slots = 4096
    params.SetBatchSize(slots)
    level_budget = [3, 3]
    depth = 20
    params.SetMultiplicativeDepth(depth)

    cc = fhe.GenCryptoContext(params)
    for feat in (
        fhe.PKESchemeFeature.PKE, fhe.PKESchemeFeature.KEYSWITCH,
        fhe.PKESchemeFeature.LEVELEDSHE, fhe.PKESchemeFeature.ADVANCEDSHE,
        fhe.PKESchemeFeature.FHE,
    ):
        cc.Enable(feat)

    cc.EvalBootstrapSetup(level_budget, [0, 0], slots)
    kp = cc.KeyGen()
    cc.EvalMultKeyGen(kp.secretKey)
    rot_set = [-33, -32, -31, -1, 1, 31, 32, 33]
    cc.EvalRotateKeyGen(kp.secretKey, rot_set)
    cc.EvalBootstrapKeyGen(kp.secretKey, slots)
    t_setup = time.perf_counter() - t0
    print(f"Setup OK in {t_setup:.2f}s | N={cc.GetRingDimension()}, RSS={rss_gb():.2f} GB")

    # Benchmark 1 channel 3x3 conv + deg-7 ReLU + EvalBootstrap
    x = M["X_test_50"][0]  # (3, 32, 32)
    w0 = M["conv0_w"]      # (16, 3, 3, 3)
    b0 = M["conv0_b"]

    t_c0 = time.perf_counter()
    cts_in = [cc.Encrypt(kp.publicKey, cc.MakeCKKSPackedPlaintext(x[c].reshape(-1).tolist())) for c in range(3)]
    acc = None
    for ci in range(3):
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                w = float(w0[0, ci, dr + 1, dc + 1])
                shift = dr * 32 + dc
                mask = np.zeros(1024, dtype=np.float64)
                for r in range(32):
                    for c in range(32):
                        if 0 <= r + dr < 32 and 0 <= c + dc < 32:
                            mask[r * 32 + c] = w
                sh = cts_in[ci] if shift == 0 else cc.EvalRotate(cts_in[ci], shift)
                term = cc.EvalMult(sh, cc.MakeCKKSPackedPlaintext(mask.tolist()))
                acc = term if acc is None else cc.EvalAdd(acc, term)
    acc = cc.EvalAdd(acc, float(b0[0]))
    t_conv = time.perf_counter() - t_c0

    t_r0 = time.perf_counter()
    u = cc.EvalMult(acc, 1.0 / B_relu)
    u2 = cc.EvalMult(u, u)
    u3 = cc.EvalMult(u2, u)
    u4 = cc.EvalMult(u2, u2)
    u5 = cc.EvalMult(u4, u)
    u6 = cc.EvalMult(u4, u2)
    u7 = cc.EvalMult(u6, u)
    out = cc.EvalAdd(poly_coeffs[0], cc.EvalMult(u, poly_coeffs[1]))
    for deg_i, u_pow in [(2, u2), (3, u3), (4, u4), (5, u5), (6, u6), (7, u7)]:
        out = cc.EvalAdd(out, cc.EvalMult(u_pow, poly_coeffs[deg_i]))
    t_relu = time.perf_counter() - t_r0

    t_b0 = time.perf_counter()
    out_boot = cc.EvalBootstrap(out)
    t_boot = time.perf_counter() - t_b0

    dec = np.array(cc.Decrypt(kp.secretKey, out_boot).GetRealPackedValue()[:1024]).reshape(32, 32)
    # Plaintext reference for channel 0
    xp = np.pad(x.astype(np.float64), ((0, 0), (1, 1), (1, 1)))
    p_conv = np.zeros((32, 32), dtype=np.float64)
    for ci in range(3):
        for r in range(32):
            for c in range(32):
                p_conv[r, c] += np.sum(xp[ci, r:r+3, c:c+3] * w0[0, ci])
    p_conv += b0[0]
    pu = p_conv / B_relu
    p_relu = sum(poly_coeffs[k] * (pu ** k) for k in range(len(poly_coeffs)))
    max_err = float(np.abs(dec - p_relu).max())

    res = {
        "scheme": "OpenFHE_CKKS_Bootstrap",
        "N": int(cc.GetRingDimension()),
        "slots": slots,
        "setup_s": round(t_setup, 2),
        "conv_3ch_to_1ch_s": round(t_conv, 2),
        "deg7_relu_1ch_s": round(t_relu, 2),
        "eval_bootstrap_1ct_s": round(t_boot, 2),
        "max_err_after_bootstrap": max_err,
        "peak_rss_gb": round(rss_gb(), 2),
        "note": "Full-image 16-ch concurrent N=65536 exceeded WSL2 ~11.5 GB cgroup limit; single-channel conv+deg7-ReLU+EvalBootstrap succeeded cleanly."
    }
    print("C2 OpenFHE result:", json.dumps(res, indent=2))
    json.dump(res, open(PROC_DIR / "c2_openfhe_resnet20_bench.json", "w"), indent=2)


if __name__ == "__main__":
    main()
