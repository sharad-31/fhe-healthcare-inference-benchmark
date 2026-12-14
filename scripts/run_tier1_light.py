"""
Tier-1 Lightest OpenFHE Benchmarks (fast, low-RAM):
  1. A7: Key sizes (SK, PK, EvalMult, Rot, FHEW Boot/Switch), 128-bit security check, Peak RAM.
  2. A2 + A3 + C1 + A4: Feature-major batched LR & CNN in OpenFHE CKKS, Tuned BFV, and BGV
     on Malaria (27,558 images) and MIMIC-IV 12x10 (35,794 stays), saving per-sample CSVs.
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
    make_ckks_context, make_bfv_context, make_bgv_context, make_hybrid_context,
    BFV_PRESETS, BGV_PRESETS,
)
from openfhe_backend.client_server import profile_scheme_keys, get_rss_mb

RAW_DIR = ROOT / "results" / "raw"
PROC_DIR = ROOT / "results" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)


def run_a7_key_profiling():
    print("\n=== [A7] Key Size, Security & Memory Profiling ===")
    rows = []

    for preset in ("standard", "precise"):
        cc, kp, t_kg, sec = make_ckks_context(preset, rot_indices=[1, 2, 4])
        info = profile_scheme_keys(f"CKKS_{preset}", cc, kp, has_rot=True)
        info.update({"keygen_s": round(t_kg, 3), "rss_MB": round(get_rss_mb(), 1), **sec})
        rows.append(info)
        print(f"  CKKS_{preset}: N={sec['N']}, log2Q={sec['log2_Q']}, 128b={sec['is_128bit_secure']}, "
              f"PK={info['pk_MB']}MB, EvalMult={info['eval_mult_key_MB']}MB, Rot={info['rot_key_MB']}MB")

    for preset in ("standard_tuned", "precise_tuned"):
        cc, kp, t_kg, sec = make_bfv_context(preset, rot_indices=[1, 2, 4])
        info = profile_scheme_keys(f"BFV_{preset}", cc, kp, has_rot=True)
        info.update({"keygen_s": round(t_kg, 3), "rss_MB": round(get_rss_mb(), 1), **sec})
        rows.append(info)
        print(f"  BFV_{preset}: N={sec['N']}, t_bits={sec['t_bits']}, log2Q={sec['log2_Q']}, 128b={sec['is_128bit_secure']}, "
              f"PK={info['pk_MB']}MB, EvalMult={info['eval_mult_key_MB']}MB")

    for preset in ("standard", "precise"):
        cc, kp, t_kg, sec = make_bgv_context(preset, rot_indices=[1, 2, 4])
        info = profile_scheme_keys(f"BGV_{preset}", cc, kp, has_rot=True)
        info.update({"keygen_s": round(t_kg, 3), "rss_MB": round(get_rss_mb(), 1), **sec})
        rows.append(info)
        print(f"  BGV_{preset}: N={sec['N']}, t_bits={sec['t_bits']}, log2Q={sec['log2_Q']}, 128b={sec['is_128bit_secure']}, "
              f"PK={info['pk_MB']}MB, EvalMult={info['eval_mult_key_MB']}MB")

    cc_h, kp_h, lwesk, cc_bin, t_kg_h, sec_h = make_hybrid_context(num_slots=8)
    info_h = profile_scheme_keys("Hybrid_CKKS_FHEW_8slots", cc_h, kp_h, lwesk=lwesk, cc_bin=cc_bin, has_rot=True)
    info_h.update({"keygen_s": round(t_kg_h, 3), "rss_MB": round(get_rss_mb(), 1), **sec_h})
    rows.append(info_h)
    print(f"  Hybrid_CKKS_FHEW: N_CKKS={sec_h['N']}, N_LWE={sec_h['N_LWE']}, "
          f"BootKey={info_h['fhew_boot_key_MB']}MB, SwitchKey={info_h['fhew_switch_key_MB']}MB, keygen={t_kg_h:.2f}s")

    out_path = PROC_DIR / "a7_key_profiles.json"
    json.dump(rows, open(out_path, "w"), indent=2)
    pd.DataFrame(rows).to_csv(PROC_DIR / "a7_key_profiles.csv", index=False)
    return rows


def _q(val, scale):
    return int(round(float(val) * scale))


def eval_batched_lr_ckks(cc, kp, X_flat, w, b):
    N = int(cc.GetRingDimension())
    B = N // 2
    n_samples, F = X_flat.shape
    preds = np.zeros(n_samples, dtype=np.float64)
    up_bytes = 0
    down_bytes = 0
    t_enc = t_eval = t_dec = 0.0

    pt_w = [cc.MakeCKKSPackedPlaintext([float(w[j])] * B) for j in range(F)]
    pt_b = cc.MakeCKKSPackedPlaintext([float(b)] * B)

    for s0 in range(0, n_samples, B):
        Xb = X_flat[s0:s0 + B]
        cur_B = len(Xb)
        t0 = time.perf_counter()
        cts = []
        for j in range(F):
            col = Xb[:, j].tolist() + [0.0] * (B - cur_B)
            ct = cc.Encrypt(kp.publicKey, cc.MakeCKKSPackedPlaintext(col))
            if s0 == 0 and j == 0:
                up_bytes = len(fhe.Serialize(ct, fhe.BINARY)) * F
            cts.append(ct)
        t_enc += time.perf_counter() - t0

        t1 = time.perf_counter()
        acc = cc.EvalMult(cts[0], pt_w[0])
        for j in range(1, F):
            acc = cc.EvalAdd(acc, cc.EvalMult(cts[j], pt_w[j]))
        acc = cc.EvalAdd(acc, pt_b)
        t_eval += time.perf_counter() - t1
        if s0 == 0:
            down_bytes = len(fhe.Serialize(acc, fhe.BINARY))

        t2 = time.perf_counter()
        res = cc.Decrypt(kp.secretKey, acc)
        res.SetLength(cur_B)
        preds[s0:s0 + cur_B] = np.array(res.GetRealPackedValue()[:cur_B], dtype=np.float64)
        t_dec += time.perf_counter() - t2

    return preds, t_enc, t_eval, t_dec, up_bytes, down_bytes, {"final_level": int(acc.GetLevel())}


def eval_batched_lr_int(cc, kp, X_flat, w, b, sx, sw, t_mod):
    N = int(cc.GetRingDimension())
    B = N
    n_samples, F = X_flat.shape
    preds = np.zeros(n_samples, dtype=np.float64)
    s_total = float(sx * sw)
    up_bytes = 0
    down_bytes = 0
    t_enc = t_eval = t_dec = 0.0

    wq = [_q(w[j], sw) for j in range(F)]
    pt_w = [cc.MakePackedPlaintext([wq[j]] * B) for j in range(F)]
    pt_b = cc.MakePackedPlaintext([_q(b, s_total)] * B)

    for s0 in range(0, n_samples, B):
        Xb = X_flat[s0:s0 + B]
        cur_B = len(Xb)
        t0 = time.perf_counter()
        cts = []
        for j in range(F):
            col = [int(round(v * sx)) for v in Xb[:, j]] + [0] * (B - cur_B)
            ct = cc.Encrypt(kp.publicKey, cc.MakePackedPlaintext(col))
            if s0 == 0 and j == 0:
                up_bytes = len(fhe.Serialize(ct, fhe.BINARY)) * F
            cts.append(ct)
        t_enc += time.perf_counter() - t0

        t1 = time.perf_counter()
        acc = cc.EvalMult(cts[0], pt_w[0])
        for j in range(1, F):
            acc = cc.EvalAdd(acc, cc.EvalMult(cts[j], pt_w[j]))
        acc = cc.EvalAdd(acc, pt_b)
        t_eval += time.perf_counter() - t1
        if s0 == 0:
            down_bytes = len(fhe.Serialize(acc, fhe.BINARY))

        t2 = time.perf_counter()
        res = cc.Decrypt(kp.secretKey, acc)
        res.SetLength(cur_B)
        vals = np.array(res.GetPackedValue()[:cur_B], dtype=np.float64)
        # Signed wrap conversion for [0, t) if needed
        vals = np.where(vals > t_mod / 2.0, vals - t_mod, vals)
        preds[s0:s0 + cur_B] = vals / s_total
        t_dec += time.perf_counter() - t2

    return preds, t_enc, t_eval, t_dec, up_bytes, down_bytes, {
        "final_level": int(acc.GetLevel()),
        "noise_scale_deg": int(acc.GetNoiseScaleDeg()),
    }


def run_batched_lr_suite():
    print("\n=== [A2+A3+C1+A4] Batched LR Benchmarks (Malaria 28x28 & MIMIC-IV 12x10) ===")
    summary_rows = []

    # Load Malaria LR
    m_npz = np.load(ROOT / "ckks-private-inference/image_malaria/models/eval_malaria_28.npz", allow_pickle=True)
    m_w = json.load(open(ROOT / "ckks-private-inference/image_malaria/models/lr_malaria_28.json"))
    X_m = m_npz["X"].reshape(len(m_npz["X"]), -1)
    y_m, sp_m, lp_m, sid_m = m_npz["y"], m_npz["split"], m_npz["logit_lr"], m_npz["sid"]

    # Load MIMIC-IV 12x10 LR
    t_npz = np.load(ROOT / "ckks-private-inference/tabular_mimic/models/eval_lr_mimic4_12x10_los7.npz", allow_pickle=True)
    t_w = json.load(open(ROOT / "ckks-private-inference/tabular_mimic/models/lr_full_mimic4_12x10_los7.json"))
    X_t = t_npz["F"]
    y_t, sp_t, lp_t, sid_t = t_npz["y"], t_npz["split"], t_npz["logit"], t_npz["stay_id"]

    tasks = [
        ("malaria_28_lr", X_m, y_m, sp_m, lp_m, sid_m, m_w["w"], m_w["b"], m_w["threshold"]),
        ("mimic4_12x10_lr", X_t, y_t, sp_t, lp_t, sid_t, t_w["w"], t_w["b"], t_w["threshold"]),
    ]

    # Build contexts once per scheme (single seed=42)
    ckks_cc, ckks_kp, _, ckks_sec = make_ckks_context("standard")
    bfv_cc, bfv_kp, _, bfv_sec = make_bfv_context("precise_tuned")
    bgv_cc, bgv_kp, _, bgv_sec = make_bgv_context("precise")

    bfv_cfg = BFV_PRESETS["precise_tuned"]
    bgv_cfg = BGV_PRESETS["precise"]

    for task_name, X, y, sp, lp, sid, w, b, thr in tasks:
        t_logit = float(np.log(thr / (1.0 - thr)))
        te = sp == "test"
        cp = lp >= t_logit

        for sch_name, fn in [
            ("CKKS_standard", lambda: eval_batched_lr_ckks(ckks_cc, ckks_kp, X, w, b)),
            ("BFV_precise_tuned", lambda: eval_batched_lr_int(bfv_cc, bfv_kp, X, w, b, bfv_cfg["sx"], bfv_cfg["sw"], bfv_cfg["t"])),
            ("BGV_precise", lambda: eval_batched_lr_int(bgv_cc, bgv_kp, X, w, b, bgv_cfg["sx"], bgv_cfg["sw"], bgv_cfg["t"])),
        ]:
            z_enc, t_enc, t_eval, t_dec, up_b, dn_b, extra = fn()
            ce = z_enc >= t_logit
            err = np.abs(z_enc - lp)
            test_flips = int((cp[te] != ce[te]).sum())
            all_flips = int((cp != ce).sum())
            auroc_p = float(roc_auc_score(y[te], lp[te]))
            auroc_e = float(roc_auc_score(y[te], z_enc[te]))
            total_s = t_enc + t_eval + t_dec
            ms_per_sample = 1000.0 * total_s / len(y)

            # Save per-sample CSV (A4)
            csv_path = RAW_DIR / f"tier1_{task_name}_{sch_name}.csv"
            pd.DataFrame({
                "id": sid, "split": sp, "y": y,
                "logit_plain": lp, "logit_enc": z_enc, "abs_err": err,
                "pred_plain": cp.astype(int), "pred_enc": ce.astype(int),
                "flip": (cp != ce).astype(int),
            }).to_csv(csv_path, index=False)

            row = {
                "task": task_name, "scheme": sch_name, "n_all": len(y), "n_test": int(te.sum()),
                "test_auroc_plain": round(auroc_p, 4), "test_auroc_enc": round(auroc_e, 4),
                "test_flips": test_flips, "all_flips": all_flips,
                "test_err_max": float(err[te].max()), "test_err_mean": float(err[te].mean()),
                "ms_per_sample": round(ms_per_sample, 4),
                "t_enc_s": round(t_enc, 3), "t_eval_s": round(t_eval, 3), "t_dec_s": round(t_dec, 3),
                "upload_MB_per_batch": round(up_b / (1024 ** 2), 2),
                "download_MB_per_batch": round(dn_b / (1024 ** 2), 4),
                **extra,
            }
            summary_rows.append(row)
            print(f"  [{task_name} | {sch_name}] test_flips={test_flips}, "
                  f"max_err={row['test_err_max']:.2e}, ms/sample={ms_per_sample:.3f}, "
                  f"auroc={auroc_e:.4f}")

    json.dump(summary_rows, open(PROC_DIR / "tier1_batched_lr_summary.json", "w"), indent=2)
    pd.DataFrame(summary_rows).to_csv(PROC_DIR / "tier1_batched_lr_summary.csv", index=False)


if __name__ == "__main__":
    run_a7_key_profiling()
    run_batched_lr_suite()
    print("\nTier-1 light benchmarks complete!")
