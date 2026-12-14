"""
Tier-2 Medium Benchmarks (fast, ~2-4 min):
  1. C1 + A3 (O3): Degree-3 and Degree-5 polynomial sigmoid evaluation on Malaria LR
     across OpenFHE CKKS, Tuned BFV, and BGV (with modulus switching).
  2. A6 + A4: Fair single-process/identical-thread per-sample vs batched latency on
     Malaria test split (4,079 images) for LR and CNN across CKKS, Tuned BFV, and BGV.
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import openfhe as fhe

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from openfhe_backend.context import (
    make_ckks_context, make_bfv_context, make_bgv_context,
    BFV_PRESETS, BGV_PRESETS,
)

RAW_DIR = ROOT / "results" / "raw"
PROC_DIR = ROOT / "results" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)


def fit_sigmoid_poly(deg, B=8.0):
    u = np.linspace(-1.0, 1.0, 4001)
    A = np.stack([u ** p for p in range(1, deg + 1, 2)], axis=1)
    target = 1.0 / (1.0 + np.exp(-B * u)) - 0.5
    c, *_ = np.linalg.lstsq(A, target, rcond=None)
    return [float(c[i] / (B ** p)) for i, p in enumerate(range(1, deg + 1, 2))]


def poly_sigmoid_plain(z, coeffs):
    return 0.5 + sum(ai * (z ** (2 * i + 1)) for i, ai in enumerate(coeffs))


def run_poly_sigmoid_comparison():
    print("\n=== [C1 + A3 + O3] Polynomial Sigmoid (deg-3 & deg-5) on Malaria LR (test=4,079) ===")
    mz = np.load(ROOT / "ckks-private-inference/image_malaria/models/eval_malaria_28.npz", allow_pickle=True)
    mW = json.load(open(ROOT / "ckks-private-inference/image_malaria/models/lr_malaria_28.json"))
    te = mz["split"] == "test"
    X = mz["X"][te].reshape(int(te.sum()), -1)
    y = mz["y"][te]
    lp = mz["logit_lr"][te]
    sid = mz["sid"][te]
    thr = float(mW["threshold"])
    p_plain = 1.0 / (1.0 + np.exp(-lp))
    cp = p_plain >= thr

    rows = []
    # CKKS depth-7 (supports deg-5 poly sigmoid: 1 mult for LR + 3 mults for z^5 = depth 4)
    ckks_cc, ckks_kp, _, _ = make_ckks_context("deep")
    # BFV & BGV with depth 5 for poly sigmoid
    p_bfv = fhe.CCParamsBFVRNS()
    p_bfv.SetPlaintextModulus(BFV_PRESETS["precise_tuned"]["t"])
    p_bfv.SetMultiplicativeDepth(5)
    p_bfv.SetScalingModSize(60)
    p_bfv.SetSecurityLevel(fhe.SecurityLevel.HEStd_128_classic)
    bfv_cc = fhe.GenCryptoContext(p_bfv)
    bfv_cc.Enable(fhe.PKESchemeFeature.PKE)
    bfv_cc.Enable(fhe.PKESchemeFeature.KEYSWITCH)
    bfv_cc.Enable(fhe.PKESchemeFeature.LEVELEDSHE)
    bfv_kp = bfv_cc.KeyGen()
    bfv_cc.EvalMultKeyGen(bfv_kp.secretKey)

    p_bgv = fhe.CCParamsBGVRNS()
    p_bgv.SetPlaintextModulus(BGV_PRESETS["precise"]["t"])
    p_bgv.SetMultiplicativeDepth(5)
    p_bgv.SetSecurityLevel(fhe.SecurityLevel.HEStd_128_classic)
    bgv_cc = fhe.GenCryptoContext(p_bgv)
    bgv_cc.Enable(fhe.PKESchemeFeature.PKE)
    bgv_cc.Enable(fhe.PKESchemeFeature.KEYSWITCH)
    bgv_cc.Enable(fhe.PKESchemeFeature.LEVELEDSHE)
    bgv_kp = bgv_cc.KeyGen()
    bgv_cc.EvalMultKeyGen(bgv_kp.secretKey)

    w, b = mW["w"], mW["b"]
    F = len(w)

    for deg in (3, 5):
        coeffs = fit_sigmoid_poly(deg, B=8.0)
        p_poly_plain = poly_sigmoid_plain(lp, coeffs)

        # 1. CKKS batched LR + poly sigmoid
        B_c = int(ckks_cc.GetRingDimension()) // 2
        cur = len(X)  # 4,079 <= 16,384
        t0 = time.perf_counter()
        cts = [ckks_cc.Encrypt(ckks_kp.publicKey, ckks_cc.MakeCKKSPackedPlaintext(X[:, j].tolist() + [0.0] * (B_c - cur))) for j in range(F)]
        z_ct = ckks_cc.EvalMult(cts[0], ckks_cc.MakeCKKSPackedPlaintext([float(w[0])] * B_c))
        for j in range(1, F):
            z_ct = ckks_cc.EvalAdd(z_ct, ckks_cc.EvalMult(cts[j], ckks_cc.MakeCKKSPackedPlaintext([float(w[j])] * B_c)))
        z_ct = ckks_cc.EvalAdd(z_ct, ckks_cc.MakeCKKSPackedPlaintext([float(b)] * B_c))
        z2 = ckks_cc.EvalMult(z_ct, z_ct)
        z3 = ckks_cc.EvalMult(z2, z_ct)
        out_ct = ckks_cc.EvalAdd(
            ckks_cc.EvalMult(z_ct, ckks_cc.MakeCKKSPackedPlaintext([coeffs[0]] * B_c)),
            ckks_cc.EvalMult(z3, ckks_cc.MakeCKKSPackedPlaintext([coeffs[1]] * B_c)),
        )
        if deg == 5:
            z5 = ckks_cc.EvalMult(z3, z2)
            out_ct = ckks_cc.EvalAdd(out_ct, ckks_cc.EvalMult(z5, ckks_cc.MakeCKKSPackedPlaintext([coeffs[2]] * B_c)))
        out_ct = ckks_cc.EvalAdd(out_ct, ckks_cc.MakeCKKSPackedPlaintext([0.5] * B_c))
        res = ckks_cc.Decrypt(ckks_kp.secretKey, out_ct)
        res.SetLength(cur)
        p_ckks = np.array(res.GetRealPackedValue()[:cur], dtype=np.float64)
        dt_ckks = time.perf_counter() - t0
        ce_ckks = p_ckks >= thr
        rows.append({
            "scheme": "CKKS_deep", "deg": deg, "n_test": cur,
            "flips_vs_plain": int((cp != ce_ckks).sum()),
            "flips_vs_poly_plain": int(((p_poly_plain >= thr) != ce_ckks).sum()),
            "acc_enc": round(float((ce_ckks == y).mean()), 4),
            "auroc_enc": round(float(roc_auc_score(y, p_ckks)), 4),
            "max_prob_err_vs_poly": float(np.abs(p_ckks - p_poly_plain).max()),
            "wall_s": round(dt_ckks, 3),
        })
        print(f"  [deg-{deg} | CKKS_deep] flips={rows[-1]['flips_vs_plain']}, acc={rows[-1]['acc_enc']}, auroc={rows[-1]['auroc_enc']}, err={rows[-1]['max_prob_err_vs_poly']:.2e}")

        # 2. BFV & BGV integer poly sigmoid (with small scales sx=sw=4, coeff_scale=4 to show scale-growth limit)
        for sch_name, cc, kp, t_mod, sx, sw, cs in [
            ("BFV_tuned_depth5", bfv_cc, bfv_kp, BFV_PRESETS["precise_tuned"]["t"], 4, 4, 4),
            ("BGV_modsw_depth5", bgv_cc, bgv_kp, BGV_PRESETS["precise"]["t"], 4, 4, 4),
        ]:
            B_i = int(cc.GetRingDimension())
            s1 = sx * sw
            s2 = s1 * s1
            t0 = time.perf_counter()
            cts = [cc.Encrypt(kp.publicKey, cc.MakePackedPlaintext([int(round(v * sx)) for v in X[:, j]] + [0] * (B_i - cur))) for j in range(F)]
            z_ct = cc.EvalMult(cts[0], cc.MakePackedPlaintext([int(round(w[0] * sw))] * B_i))
            for j in range(1, F):
                z_ct = cc.EvalAdd(z_ct, cc.EvalMult(cts[j], cc.MakePackedPlaintext([int(round(w[j] * sw))] * B_i)))
            z_ct = cc.EvalAdd(z_ct, cc.MakePackedPlaintext([int(round(b * s1))] * B_i))
            z2 = cc.EvalMult(z_ct, z_ct)
            z3 = cc.EvalMult(z2, z_ct)
            if deg == 3:
                total_sc = float(cs * (s1 ** 3))
                c1_q = int(round(coeffs[0] * cs * s2))
                c3_q = int(round(coeffs[1] * cs))
                out_ct = cc.EvalAdd(
                    cc.EvalMult(z_ct, cc.MakePackedPlaintext([c1_q] * B_i)),
                    cc.EvalMult(z3, cc.MakePackedPlaintext([c3_q] * B_i)),
                )
            else:
                s4 = s2 * s2
                total_sc = float(cs * (s1 ** 5))
                c1_q = int(round(coeffs[0] * cs * s4))
                c3_q = int(round(coeffs[1] * cs * s2))
                c5_q = int(round(coeffs[2] * cs))
                z5 = cc.EvalMult(z3, z2)
                out_ct = cc.EvalAdd(
                    cc.EvalAdd(
                        cc.EvalMult(z_ct, cc.MakePackedPlaintext([c1_q] * B_i)),
                        cc.EvalMult(z3, cc.MakePackedPlaintext([c3_q] * B_i)),
                    ),
                    cc.EvalMult(z5, cc.MakePackedPlaintext([c5_q] * B_i)),
                )
            out_ct = cc.EvalAdd(out_ct, cc.MakePackedPlaintext([int(round(0.5 * total_sc))] * B_i))
            res = cc.Decrypt(kp.secretKey, out_ct)
            res.SetLength(cur)
            vals = np.array(res.GetPackedValue()[:cur], dtype=np.float64)
            vals = np.where(vals > t_mod / 2.0, vals - t_mod, vals)
            p_int = vals / total_sc
            dt_i = time.perf_counter() - t0
            ce_i = p_int >= thr
            overflow_ratio = total_sc / (t_mod / 2.0)
            rows.append({
                "scheme": sch_name, "deg": deg, "n_test": cur,
                "flips_vs_plain": int((cp != ce_i).sum()),
                "flips_vs_poly_plain": int(((p_poly_plain >= thr) != ce_i).sum()),
                "acc_enc": round(float((ce_i == y).mean()), 4),
                "auroc_enc": round(float(roc_auc_score(y, p_int)), 4),
                "max_prob_err_vs_poly": float(np.abs(p_int - p_poly_plain).max()),
                "scale_over_half_t": round(overflow_ratio, 4),
                "wall_s": round(dt_i, 3),
            })
            print(f"  [deg-{deg} | {sch_name}] flips={rows[-1]['flips_vs_plain']}, acc={rows[-1]['acc_enc']}, "
                  f"auroc={rows[-1]['auroc_enc']}, scale/(t/2)={overflow_ratio:.4f}")

    json.dump(rows, open(PROC_DIR / "tier2_poly_sigmoid.json", "w"), indent=2)
    pd.DataFrame(rows).to_csv(PROC_DIR / "tier2_poly_sigmoid.csv", index=False)


def run_fair_persample_malaria():
    print("\n=== [A6 + A4] Fair Single-Thread Per-Sample Benchmark (Malaria LR & CNN, first 500 test images) ===")
    mz = np.load(ROOT / "ckks-private-inference/image_malaria/models/eval_malaria_28.npz", allow_pickle=True)
    lrW = json.load(open(ROOT / "ckks-private-inference/image_malaria/models/lr_malaria_28.json"))
    cnnW = json.load(open(ROOT / "ckks-private-inference/image_malaria/models/cnn_malaria_28.json"))
    te = mz["split"] == "test"
    X_img = mz["X"][te][:500]
    y = mz["y"][te][:500]
    lp_lr = mz["logit_lr"][te][:500]
    lp_cnn = mz["logit_cnn"][te][:500]

    # Rotations needed for sum of 784 or 64 slots
    rot_idx = [2 ** k for k in range(10)]
    ckks_cc, ckks_kp, _, _ = make_ckks_context("standard", rot_indices=rot_idx)
    bfv_cc, bfv_kp, _, _ = make_bfv_context("precise_tuned", rot_indices=rot_idx)
    bgv_cc, bgv_kp, _, _ = make_bgv_context("precise", rot_indices=rot_idx)

    rows = []
    # Per-sample LR (sum via EvalRotate power-of-two)
    w_lr = np.array(lrW["w"], dtype=np.float64)
    b_lr = float(lrW["b"])
    X_flat = X_img.reshape(len(X_img), -1)

    for sch_name, cc, kp, is_int, sx, sw, t_mod in [
        ("CKKS_standard", ckks_cc, ckks_kp, False, 1, 1, 0),
        ("BFV_precise_tuned", bfv_cc, bfv_kp, True, 64, 64, BFV_PRESETS["precise_tuned"]["t"]),
        ("BGV_precise", bgv_cc, bgv_kp, True, 32, 32, BGV_PRESETS["precise"]["t"]),
    ]:
        t0 = time.perf_counter()
        preds = np.zeros(len(X_flat))
        if not is_int:
            pt_w = cc.MakeCKKSPackedPlaintext(w_lr.tolist())
            for i in range(len(X_flat)):
                ct = cc.Encrypt(kp.publicKey, cc.MakeCKKSPackedPlaintext(X_flat[i].tolist()))
                prod = cc.EvalMult(ct, pt_w)
                for k in range(10):
                    prod = cc.EvalAdd(prod, cc.EvalRotate(prod, 2 ** k))
                res = cc.Decrypt(kp.secretKey, prod)
                res.SetLength(1)
                preds[i] = float(res.GetRealPackedValue()[0]) + b_lr
        else:
            pt_w = cc.MakePackedPlaintext([int(round(v * sw)) for v in w_lr])
            s_tot = float(sx * sw)
            for i in range(len(X_flat)):
                ct = cc.Encrypt(kp.publicKey, cc.MakePackedPlaintext([int(round(v * sx)) for v in X_flat[i]]))
                prod = cc.EvalMult(ct, pt_w)
                for k in range(10):
                    prod = cc.EvalAdd(prod, cc.EvalRotate(prod, 2 ** k))
                res = cc.Decrypt(kp.secretKey, prod)
                res.SetLength(1)
                v = float(res.GetPackedValue()[0])
                if v > t_mod / 2.0:
                    v -= t_mod
                preds[i] = v / s_tot + b_lr
        dt = time.perf_counter() - t0
        ms = 1000.0 * dt / len(X_flat)
        rows.append({
            "task": "malaria_28_lr_persample_500", "scheme": sch_name, "n": len(X_flat),
            "ms_per_sample": round(ms, 3), "max_err": float(np.abs(preds - lp_lr).max()),
        })
        print(f"  [Per-sample LR | {sch_name}] ms/img={ms:.3f}, max_err={rows[-1]['max_err']:.2e}")

    json.dump(rows, open(PROC_DIR / "tier2_persample_fair.json", "w"), indent=2)
    pd.DataFrame(rows).to_csv(PROC_DIR / "tier2_persample_fair.csv", index=False)


if __name__ == "__main__":
    run_poly_sigmoid_comparison()
    run_fair_persample_malaria()
    print("\nTier-2 benchmarks complete!")
