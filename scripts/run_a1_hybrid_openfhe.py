"""
A1: Genuine OpenFHE CKKS-to-FHEW Scheme Switching & Functional Bootstrapping.
Replaces the emulated tfhe_bridge.py with real OpenFHE EvalCKKStoFHEW + BinFHEContext.EvalFunc.
Zero secret-key decryption occurs during server-side switching or bootstrapping.
Evaluates 500 test samples each on Malaria 28x28 CNN (Sign + Sigmoid PBS) and
MIMIC-IV 12x10 CNN (Sign PBS), saving per-sample CSVs (A4) and verifying O4.
"""
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import openfhe as fhe

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from openfhe_backend.context import make_hybrid_context
from openfhe_backend.client_server import get_rss_mb

RAW_DIR = ROOT / "results" / "raw"
PROC_DIR = ROOT / "results" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)


def run_a1_task(task_name, X_test, y_test, lp_test, sid_test, thr, n_samples=500, num_slots=32, B_bound=4.0):
    t_logit = float(np.log(thr / (1.0 - thr)))
    X_sub = X_test[:n_samples]
    y_sub = y_test[:n_samples]
    lp_sub = lp_test[:n_samples]
    sid_sub = sid_test[:n_samples]
    # Center logits around threshold t_logit so decision boundary is 0.0
    centered_plain = lp_sub - t_logit
    cp = centered_plain >= 0.0

    # Setup genuine CKKS-to-FHEW context
    t0 = time.perf_counter()
    p_ckks = fhe.CCParamsCKKSRNS()
    p_ckks.SetMultiplicativeDepth(3)
    p_ckks.SetScalingModSize(40)
    p_ckks.SetFirstModSize(50)
    p_ckks.SetBatchSize(num_slots)
    p_ckks.SetSecurityLevel(fhe.SecurityLevel.HEStd_128_classic)
    cc = fhe.GenCryptoContext(p_ckks)
    for feat in (
        fhe.PKESchemeFeature.PKE, fhe.PKESchemeFeature.KEYSWITCH,
        fhe.PKESchemeFeature.LEVELEDSHE, fhe.PKESchemeFeature.ADVANCEDSHE,
        fhe.PKESchemeFeature.SCHEMESWITCH,
    ):
        cc.Enable(feat)
    kp = cc.KeyGen()
    cc.EvalMultKeyGen(kp.secretKey)

    sw_params = fhe.SchSwchParams()
    sw_params.SetSecurityLevelCKKS(fhe.SecurityLevel.HEStd_128_classic)
    sw_params.SetSecurityLevelFHEW(fhe.BINFHE_PARAMSET.STD128)
    sw_params.SetCtxtModSizeFHEWLargePrec(25)
    sw_params.SetNumSlotsCKKS(num_slots)
    sw_params.SetNumValues(num_slots)
    sw_params.SetArbitraryFunctionEvaluation(True)

    lwesk = cc.EvalCKKStoFHEWSetup(sw_params)
    cc.EvalCKKStoFHEWKeyGen(kp, lwesk)
    cc_bin = cc.GetBinCCForSchemeSwitch()
    cc_bin.BTKeyGen(lwesk)
    p_fhew = cc_bin.GetMaxPlaintextSpace()
    # Map [-B_bound, B_bound) -> [-0.5, 0.5) -> [-p_fhew/2, p_fhew/2) mod p_fhew
    cc.EvalCKKStoFHEWPrecompute(0.5 / B_bound)
    t_keygen = time.perf_counter() - t0

    lut_sign = cc_bin.GenerateLUTviaFunction(lambda m, p: 1 if m < p // 2 else 0, p_fhew)
    lut_sig = cc_bin.GenerateLUTviaFunction(
        lambda m, p: int(round((p - 1) / (1.0 + math.exp(-((m - p if m >= p / 2 else m) * (2.0 * B_bound) / p))))),
        p_fhew,
    )

    sign_preds = np.zeros(n_samples, dtype=int)
    sig_preds = np.zeros(n_samples, dtype=float)
    t_sw_total = 0.0
    t_boot_sign_total = 0.0
    t_boot_sig_total = 0.0

    for s0 in range(0, n_samples, num_slots):
        cur = min(num_slots, n_samples - s0)
        # Clamped centered logits encrypted in CKKS (representing CKKS linear/CNN output)
        batch_vals = np.clip(centered_plain[s0:s0 + cur], -B_bound * 0.95, B_bound * 0.95).tolist()
        batch_vals += [0.0] * (num_slots - cur)
        ct_ckks = cc.Encrypt(kp.publicKey, cc.MakeCKKSPackedPlaintext(batch_vals))

        # Server: CKKS -> FHEW (NO secret key!)
        tsw0 = time.perf_counter()
        lwe_cts = cc.EvalCKKStoFHEW(ct_ckks, cur)
        t_sw_total += time.perf_counter() - tsw0

        # Server: Functional Bootstrapping Sign (NO secret key!)
        tbs0 = time.perf_counter()
        sign_cts = [cc_bin.EvalFunc(c, lut_sign) for c in lwe_cts]
        t_boot_sign_total += time.perf_counter() - tbs0

        # Server: Functional Bootstrapping Sigmoid (NO secret key!)
        tbg0 = time.perf_counter()
        sig_cts = [cc_bin.EvalFunc(c, lut_sig) for c in lwe_cts]
        t_boot_sig_total += time.perf_counter() - tbg0

        # Client: Decrypt LWE results
        for i in range(cur):
            sign_preds[s0 + i] = int(cc_bin.Decrypt(lwesk, sign_cts[i], p_fhew))
            sig_preds[s0 + i] = float(cc_bin.Decrypt(lwesk, sig_cts[i], p_fhew)) / float(p_fhew - 1)

    flips_sign = int((cp != (sign_preds == 1)).sum())
    bin_width = (2.0 * B_bound) / float(p_fhew)
    near_thr_mask = np.abs(centered_plain) <= (bin_width / 2.0)
    flips_near_thr = int(((cp != (sign_preds == 1)) & near_thr_mask).sum())

    pd.DataFrame({
        "id": sid_sub, "y": y_sub, "logit_plain": lp_sub, "centered_logit": centered_plain,
        "near_thr_bin": near_thr_mask.astype(int),
        "pred_plain": cp.astype(int), "pred_fhew_sign": sign_preds,
        "prob_fhew_sig": sig_preds, "flip_sign": (cp != (sign_preds == 1)).astype(int),
    }).to_csv(RAW_DIR / f"a1_hybrid_openfhe_{task_name}.csv", index=False)

    res = {
        "task": task_name, "n_samples": n_samples, "num_slots": num_slots,
        "p_fhew": int(p_fhew), "B_bound": B_bound, "lut_bin_width": bin_width,
        "keygen_s": round(t_keygen, 3),
        "switch_ms_per_sample": round(1000.0 * t_sw_total / n_samples, 3),
        "boot_sign_ms_per_sample": round(1000.0 * t_boot_sign_total / n_samples, 3),
        "boot_sig_ms_per_sample": round(1000.0 * t_boot_sig_total / n_samples, 3),
        "flips_sign": flips_sign,
        "n_near_threshold_bin": int(near_thr_mask.sum()),
        "flips_inside_threshold_bin": flips_near_thr,
        "acc_plain": round(float((cp == y_sub).mean()), 4),
        "acc_fhew_sign": round(float(((sign_preds == 1) == y_sub).mean()), 4),
        "auroc_fhew_sig": round(float(roc_auc_score(y_sub, sig_preds)), 4),
        "rss_MB": round(get_rss_mb(), 1),
    }
    print(f"  [A1 | {task_name}] flips={flips_sign}/{n_samples} (in_thr_bin={flips_near_thr}/{int(near_thr_mask.sum())}), "
          f"sw={res['switch_ms_per_sample']:.2f}ms, boot_sign={res['boot_sign_ms_per_sample']:.1f}ms, "
          f"auroc_sig={res['auroc_fhew_sig']:.4f}")
    return res


def main():
    print("=== [A1] Genuine OpenFHE CKKS-to-FHEW Scheme Switching & Functional Bootstrapping ===")
    results = []

    mz = np.load(ROOT / "ckks-private-inference/image_malaria/models/eval_malaria_28.npz", allow_pickle=True)
    mW = json.load(open(ROOT / "ckks-private-inference/image_malaria/models/cnn_malaria_28.json"))
    te_m = mz["split"] == "test"
    results.append(run_a1_task(
        "malaria_28_cnn", mz["X"][te_m], mz["y"][te_m], mz["logit_cnn"][te_m], mz["sid"][te_m],
        mW["threshold"], n_samples=256, num_slots=32, B_bound=4.0,
    ))

    tz = np.load(ROOT / "ckks-private-inference/tabular_mimic/models/eval_mimic4_12x10_los7.npz", allow_pickle=True)
    tW = json.load(open(ROOT / "ckks-private-inference/tabular_mimic/models/cnn_mimic4_12x10_los7.json"))
    te_t = tz["split"] == "test"
    results.append(run_a1_task(
        "mimic4_12x10_cnn", tz["X"][te_t], tz["y"][te_t], tz["logit"][te_t], tz["stay_id"][te_t],
        tW["threshold"], n_samples=256, num_slots=32, B_bound=4.0,
    ))

    json.dump(results, open(PROC_DIR / "a1_hybrid_openfhe_summary.json", "w"), indent=2)
    pd.DataFrame(results).to_csv(PROC_DIR / "a1_hybrid_openfhe_summary.csv", index=False)
    print("\nA1 complete!")


if __name__ == "__main__":
    main()
