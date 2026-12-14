"""
A3: Training-data range analysis for BFV parameter tuning and O2 wrap-around verification.
Computes maximum intermediate magnitudes across all layers on the training split,
evaluates overflow against (-t/2, t/2) for existing vs tuned (s_x, s_w, t),
and checks O2 (logits exceeding t / (2 * total_scale) = 16.0 in Malaria CNN).
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "intermediate"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def analyze_malaria():
    npz = np.load(ROOT / "ckks-private-inference/image_malaria/models/eval_malaria_28.npz", allow_pickle=True)
    X, split, lp_cnn, lp_lr = npz["X"], npz["split"], npz["logit_cnn"], npz["logit_lr"]
    tr = split == "train"
    te = split == "test"

    cnn_w = json.load(open(ROOT / "ckks-private-inference/image_malaria/models/cnn_malaria_28.json"))
    lr_w = json.load(open(ROOT / "ckks-private-inference/image_malaria/models/lr_malaria_28.json"))

    # Conv intermediate max on training split
    ker = np.array(cnn_w["conv_w"])  # (4, 7, 7)
    cb = np.array(cnn_w["conv_b"])   # (4,)
    stride, kh, kw = 3, 7, 7
    max_conv = 0.0
    X_tr = X[tr]
    for r in range(0, 28 - kh + 1, stride):
        for c in range(0, 28 - kw + 1, stride):
            patch = X_tr[:, r:r+kh, c:c+kw]  # (N, 7, 7)
            conv_out = np.einsum("nhw,chw->nc", patch, ker) + cb[None, :]
            max_conv = max(max_conv, float(np.abs(conv_out).max()))

    results = {
        "malaria_28_cnn": {
            "train_max_abs_x": float(np.abs(X_tr).max()),
            "train_max_abs_conv": max_conv,
            "train_max_abs_conv_sq": max_conv ** 2,
            "train_max_abs_logit": float(np.abs(lp_cnn[tr]).max()),
            "test_max_abs_logit": float(np.abs(lp_cnn[te]).max()),
            "test_n_logit_gt_16": int((np.abs(lp_cnn[te]) > 16.0).sum()),
            "all_n_logit_gt_16": int((np.abs(lp_cnn) > 16.0).sum()),
        },
        "malaria_28_lr": {
            "train_max_abs_x": float(np.abs(X_tr).max()),
            "train_max_abs_logit": float(np.abs(lp_lr[tr]).max()),
            "test_max_abs_logit": float(np.abs(lp_lr[te]).max()),
        }
    }
    return results


def analyze_mimic():
    results = {}
    for ds in ("mimic3", "mimic4"):
        for grid in ("12x10", "12x5"):
            tag = f"{ds}_{grid}_los7"
            npz_cnn = np.load(ROOT / f"ckks-private-inference/tabular_mimic/models/eval_{tag}.npz", allow_pickle=True)
            npz_lr = np.load(ROOT / f"ckks-private-inference/tabular_mimic/models/eval_lr_{tag}.npz", allow_pickle=True)
            tr = npz_cnn["split"] == "train"
            te = npz_cnn["split"] == "test"
            results[f"{tag}_cnn"] = {
                "train_max_abs_x": float(np.abs(npz_cnn["X"][tr]).max()),
                "train_max_abs_s": float(np.abs(npz_cnn["S"][tr]).max()),
                "train_max_abs_logit": float(np.abs(npz_cnn["logit"][tr]).max()),
                "test_max_abs_logit": float(np.abs(npz_cnn["logit"][te]).max()),
            }
            results[f"{tag}_lr"] = {
                "train_max_abs_logit": float(np.abs(npz_lr["logit"][tr]).max()),
                "test_max_abs_logit": float(np.abs(npz_lr["logit"][te]).max()),
            }
    return results


def recommend_bfv_params(summary):
    # Legacy TenSEAL presets:
    # standard: t = 1073872897 (30-bit), sx=32, sw=32 -> s_total_cnn = 32^5 = 33,554,432 -> t/(2*s_total) = 16.0
    # precise:  t = 1099511922689 (40-bit), sx=128, sw=128 -> s_total_cnn = 128^5 = 34,359,738,368 -> t/(2*s_total) = 16.0
    max_cnn_logit = max(v["train_max_abs_logit"] for k, v in summary.items() if k.endswith("_cnn"))
    max_lr_logit = max(v["train_max_abs_logit"] for k, v in summary.items() if k.endswith("_lr"))
    # With 1.5x safety margin on max_cnn_logit:
    safe_range = 1.5 * max_cnn_logit
    # If we target t ~ 60-bit prime (OpenFHE BFV supports up to 60-bit plaintext modulus natively)
    # e.g., t = 1152921504606830593 (60-bit, t/2 ~ 5.76e17) or 50-bit t ~ 1.125e15 (t/2 ~ 5.62e14):
    # For CNN s_total = (sx * sw)^2 * sw:
    # With sx = sw = 128 -> s_total = 3.44e10. Needed t/2 > 3.44e10 * safe_range ~ 1.5e12 -> 42+ bit t!
    # With 50-bit t (t/2 = 5.62e14) and sx=sw=128, headroom = 5.62e14 / 3.44e10 = 16,384 (vs 16.0 in legacy!)
    # With 55-bit or 60-bit t and sx=sw=256 (s_total = 256^5 = 1.10e12), 60-bit t/2 = 5.76e17 -> headroom ~ 524,288!
    return {
        "max_train_cnn_logit": max_cnn_logit,
        "max_train_lr_logit": max_lr_logit,
        "safe_cnn_logit_bound_1_5x": safe_range,
        "legacy_cnn_headroom": 16.0,
        "recommended_openfhe_bfv": {
            "standard_tuned": {"sx": 64, "sw": 64, "t_bits": 45, "headroom": "~1.6e4"},
            "precise_tuned": {"sx": 128, "sw": 128, "t_bits": 55, "headroom": "~5.2e5"},
            "note": "In OpenFHE BFV, verify (log2(Q), N) against HE Security Standard 128-bit bounds (N=8192 <=218b, N=16384 <=438b, N=32768 <=881b)."
        }
    }


def main():
    summary = {}
    summary.update(analyze_malaria())
    summary.update(analyze_mimic())
    rec = recommend_bfv_params(summary)
    out = {"range_analysis": summary, "bfv_recommendations": rec}
    out_path = OUT_DIR / "a3_range_analysis.json"
    json.dump(out, open(out_path, "w"), indent=2)
    print(json.dumps(out, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
