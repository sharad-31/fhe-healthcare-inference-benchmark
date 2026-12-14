"""
Tier-1 Part 2 (Light OpenFHE Benchmarks):
  1. A7: Fix Hybrid FHEW Boot/Switch key-size extraction + strict serialized ServerEvaluator E2E test.
  2. A2+A3+C1+A4: Remaining MIMIC LR configs (MIMIC-III 12x10, 12x5; MIMIC-IV 12x5) across CKKS, Tuned BFV, BGV.
  3. A2+A3+C1+A4: Feature-major Batched CNN on Malaria 28x28 and MIMIC-III/IV across CKKS, Tuned BFV (0 O2 overflow), BGV.
"""
import json
import sys
import tempfile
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
from openfhe_backend.client_server import profile_scheme_keys, ServerEvaluator, get_rss_mb

RAW_DIR = ROOT / "results" / "raw"
PROC_DIR = ROOT / "results" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)


def run_a7_hybrid_and_e2e_check():
    print("\n=== [A7] Hybrid Key-Size Fix & Serialized ServerEvaluator E2E Check ===")
    cc_h, kp_h, lwesk, cc_bin, t_kg_h, sec_h = make_hybrid_context(num_slots=8)
    info_h = profile_scheme_keys("Hybrid_CKKS_FHEW_8slots", cc_h, kp_h, lwesk=lwesk, cc_bin=cc_bin, has_rot=True)
    info_h.update({"keygen_s": round(t_kg_h, 3), "rss_MB": round(get_rss_mb(), 1), **sec_h})
    print("  Hybrid keys:", json.dumps(info_h, indent=2))

    # Update a7_key_profiles.{json,csv}
    p_json = PROC_DIR / "a7_key_profiles.json"
    if p_json.exists():
        rows = [r for r in json.load(open(p_json)) if not r["scheme"].startswith("Hybrid_")]
    else:
        rows = []
    rows.append(info_h)
    json.dump(rows, open(p_json, "w"), indent=2)
    pd.DataFrame(rows).to_csv(PROC_DIR / "a7_key_profiles.csv", index=False)

    # Strict Client/Server E2E verification (CKKS)
    cc, kp, _, _ = make_ckks_context("standard")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        cc_bytes = fhe.Serialize(cc, fhe.BINARY)
        pk_bytes = fhe.Serialize(kp.publicKey, fhe.BINARY)
        mult_path = str(d / "mult.bin")
        cc.SerializeEvalMultKey(mult_path, fhe.BINARY)

        # Client encrypts
        ct_in_bytes = fhe.Serialize(cc.Encrypt(kp.publicKey, cc.MakeCKKSPackedPlaintext([2.0, -3.0])), fhe.BINARY)

        # Server deserializes ONLY public/eval bundle (no secretKey!)
        fhe.ClearEvalMultKeys()
        srv = ServerEvaluator.from_serialized_bundle(cc_bytes, pk_bytes, mult_path)
        ct_in = fhe.DeserializeCiphertextString(ct_in_bytes, fhe.BINARY)
        ct_sq = srv.cc.EvalMult(ct_in, ct_in)
        ct_out_bytes = fhe.Serialize(ct_sq, fhe.BINARY)

        # Client decrypts
        ct_out = fhe.DeserializeCiphertextString(ct_out_bytes, fhe.BINARY)
        res = cc.Decrypt(kp.secretKey, ct_out)
        res.SetLength(2)
        vals = res.GetRealPackedValue()[:2]
        assert abs(vals[0] - 4.0) < 1e-4 and abs(vals[1] - 9.0) < 1e-4, f"E2E mismatch: {vals}"
        print(f"  [OK] Serialized Client->Server->Client E2E verified: [2, -3]^2 -> {[round(v, 5) for v in vals]}")


def _q(val, scale):
    return int(round(float(val) * scale))


def eval_batched_lr_ckks(cc, kp, X_flat, w, b):
    N = int(cc.GetRingDimension())
    B = N // 2
    n_samples, F = X_flat.shape
    preds = np.zeros(n_samples, dtype=np.float64)
    up_bytes = down_bytes = 0
    t_enc = t_eval = t_dec = 0.0
    pt_w = [cc.MakeCKKSPackedPlaintext([float(w[j])] * B) for j in range(F)]
    pt_b = cc.MakeCKKSPackedPlaintext([float(b)] * B)
    for s0 in range(0, n_samples, B):
        Xb = X_flat[s0:s0 + B]
        cur_B = len(Xb)
        t0 = time.perf_counter()
        cts = []
        for j in range(F):
            ct = cc.Encrypt(kp.publicKey, cc.MakeCKKSPackedPlaintext(Xb[:, j].tolist() + [0.0] * (B - cur_B)))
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
    up_bytes = down_bytes = 0
    t_enc = t_eval = t_dec = 0.0
    pt_w = [cc.MakePackedPlaintext([_q(w[j], sw)] * B) for j in range(F)]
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
        vals = np.where(vals > t_mod / 2.0, vals - t_mod, vals)
        preds[s0:s0 + cur_B] = vals / s_total
        t_dec += time.perf_counter() - t2
    return preds, t_enc, t_eval, t_dec, up_bytes, down_bytes, {"final_level": int(acc.GetLevel())}


def eval_batched_cnn_ckks(cc, kp, X, W, S=None, stride=3, is_mimic=False):
    N = int(cc.GetRingDimension())
    B = N // 2
    n_samples, H, W_dim = X.shape
    conv_w = np.array(W["conv_w"], dtype=np.float64)
    conv_b = np.array(W["conv_b"], dtype=np.float64)
    fc_w = np.array(W["fc_conv_w"] if is_mimic else W["fc_w"], dtype=np.float64)
    bias = float(W["bias"])
    C, kh, kw = conv_w.shape
    side_h = (H - kh) // stride + 1
    side_w = (W_dim - kw) // stride + 1

    # Pre-encode plaintext weights
    pt_kw = [[[cc.MakeCKKSPackedPlaintext([float(conv_w[c, i, j])] * B) for j in range(kw)] for i in range(kh)] for c in range(C)]
    pt_cb = [cc.MakeCKKSPackedPlaintext([float(conv_b[c])] * B) for c in range(C)]
    pt_fc = [[cc.MakeCKKSPackedPlaintext([float(fc_w[c, wi])] * B) for wi in range(side_h * side_w)] for c in range(C)]
    pt_bias = cc.MakeCKKSPackedPlaintext([bias] * B)
    pt_sw = [cc.MakeCKKSPackedPlaintext([float(v)] * B) for v in W["static_w"]] if is_mimic else []

    preds = np.zeros(n_samples, dtype=np.float64)
    up_bytes = down_bytes = 0
    t_enc = t_eval = t_dec = 0.0
    for s0 in range(0, n_samples, B):
        Xb = X[s0:s0 + B]
        cur_B = len(Xb)
        t0 = time.perf_counter()
        grid_cts = [[cc.Encrypt(kp.publicKey, cc.MakeCKKSPackedPlaintext(Xb[:, r, c].tolist() + [0.0] * (B - cur_B)))
                     for c in range(W_dim)] for r in range(H)]
        stat_cts = []
        if is_mimic:
            Sb = S[s0:s0 + B]
            stat_cts = [cc.Encrypt(kp.publicKey, cc.MakeCKKSPackedPlaintext(Sb[:, j].tolist() + [0.0] * (B - cur_B)))
                        for j in range(Sb.shape[1])]
        if s0 == 0:
            up_bytes = len(fhe.Serialize(grid_cts[0][0], fhe.BINARY)) * (H * W_dim + len(stat_cts))
        t_enc += time.perf_counter() - t0

        t1 = time.perf_counter()
        acc = None
        for ch in range(C):
            wi = 0
            for r0 in range(0, H - kh + 1, stride):
                for c0 in range(0, W_dim - kw + 1, stride):
                    s_acc = None
                    for i in range(kh):
                        for j in range(kw):
                            term = cc.EvalMult(grid_cts[r0 + i][c0 + j], pt_kw[ch][i][j])
                            s_acc = term if s_acc is None else cc.EvalAdd(s_acc, term)
                    y = cc.EvalAdd(s_acc, pt_cb[ch])
                    y_sq = cc.EvalMult(y, y)
                    fc_term = cc.EvalMult(y_sq, pt_fc[ch][wi])
                    acc = fc_term if acc is None else cc.EvalAdd(acc, fc_term)
                    wi += 1
        if is_mimic:
            for j, s_ct in enumerate(stat_cts):
                acc = cc.EvalAdd(acc, cc.EvalMult(s_ct, pt_sw[j]))
        acc = cc.EvalAdd(acc, pt_bias)
        t_eval += time.perf_counter() - t1
        if s0 == 0:
            down_bytes = len(fhe.Serialize(acc, fhe.BINARY))

        t2 = time.perf_counter()
        res = cc.Decrypt(kp.secretKey, acc)
        res.SetLength(cur_B)
        preds[s0:s0 + cur_B] = np.array(res.GetRealPackedValue()[:cur_B], dtype=np.float64)
        t_dec += time.perf_counter() - t2
    return preds, t_enc, t_eval, t_dec, up_bytes, down_bytes, {"final_level": int(acc.GetLevel())}


def eval_batched_cnn_int(cc, kp, X, W, sx, sw, t_mod, S=None, stride=3, is_mimic=False):
    N = int(cc.GetRingDimension())
    B = N
    n_samples, H, W_dim = X.shape
    conv_w = np.array(W["conv_w"], dtype=np.float64)
    conv_b = np.array(W["conv_b"], dtype=np.float64)
    fc_w = np.array(W["fc_conv_w"] if is_mimic else W["fc_w"], dtype=np.float64)
    bias = float(W["bias"])
    C, kh, kw = conv_w.shape
    side_h = (H - kh) // stride + 1
    side_w = (W_dim - kw) // stride + 1

    s_conv = sx * sw
    s_total = float((s_conv ** 2) * sw)
    pt_kw = [[[cc.MakePackedPlaintext([_q(conv_w[c, i, j], sw)] * B) for j in range(kw)] for i in range(kh)] for c in range(C)]
    pt_cb = [cc.MakePackedPlaintext([_q(conv_b[c], s_conv)] * B) for c in range(C)]
    pt_fc = [[cc.MakePackedPlaintext([_q(fc_w[c, wi], sw)] * B) for wi in range(side_h * side_w)] for c in range(C)]
    pt_bias = cc.MakePackedPlaintext([_q(bias, s_total)] * B)
    s_stat_w = int(round(s_total)) // sx
    pt_sw = [cc.MakePackedPlaintext([_q(v, s_stat_w)] * B) for v in W["static_w"]] if is_mimic else []

    preds = np.zeros(n_samples, dtype=np.float64)
    up_bytes = down_bytes = 0
    t_enc = t_eval = t_dec = 0.0
    for s0 in range(0, n_samples, B):
        Xb = X[s0:s0 + B]
        cur_B = len(Xb)
        t0 = time.perf_counter()
        grid_cts = [[cc.Encrypt(kp.publicKey, cc.MakePackedPlaintext([_q(v, sx) for v in Xb[:, r, c]] + [0] * (B - cur_B)))
                     for c in range(W_dim)] for r in range(H)]
        stat_cts = []
        if is_mimic:
            Sb = S[s0:s0 + B]
            stat_cts = [cc.Encrypt(kp.publicKey, cc.MakePackedPlaintext([_q(v, sx) for v in Sb[:, j]] + [0] * (B - cur_B)))
                        for j in range(Sb.shape[1])]
        if s0 == 0:
            up_bytes = len(fhe.Serialize(grid_cts[0][0], fhe.BINARY)) * (H * W_dim + len(stat_cts))
        t_enc += time.perf_counter() - t0

        t1 = time.perf_counter()
        acc = None
        for ch in range(C):
            wi = 0
            for r0 in range(0, H - kh + 1, stride):
                for c0 in range(0, W_dim - kw + 1, stride):
                    s_acc = None
                    for i in range(kh):
                        for j in range(kw):
                            term = cc.EvalMult(grid_cts[r0 + i][c0 + j], pt_kw[ch][i][j])
                            s_acc = term if s_acc is None else cc.EvalAdd(s_acc, term)
                    y = cc.EvalAdd(s_acc, pt_cb[ch])
                    y_sq = cc.EvalMult(y, y)
                    fc_term = cc.EvalMult(y_sq, pt_fc[ch][wi])
                    acc = fc_term if acc is None else cc.EvalAdd(acc, fc_term)
                    wi += 1
        if is_mimic:
            for j, s_ct in enumerate(stat_cts):
                acc = cc.EvalAdd(acc, cc.EvalMult(s_ct, pt_sw[j]))
        acc = cc.EvalAdd(acc, pt_bias)
        t_eval += time.perf_counter() - t1
        if s0 == 0:
            down_bytes = len(fhe.Serialize(acc, fhe.BINARY))

        t2 = time.perf_counter()
        res = cc.Decrypt(kp.secretKey, acc)
        res.SetLength(cur_B)
        vals = np.array(res.GetPackedValue()[:cur_B], dtype=np.float64)
        vals = np.where(vals > t_mod / 2.0, vals - t_mod, vals)
        preds[s0:s0 + cur_B] = vals / s_total
        t_dec += time.perf_counter() - t2
    return preds, t_enc, t_eval, t_dec, up_bytes, down_bytes, {"final_level": int(acc.GetLevel())}


def record_run(summary_rows, task_name, sch_name, y, sp, lp, sid, thr, fn):
    t_logit = float(np.log(thr / (1.0 - thr)))
    te = sp == "test"
    cp = lp >= t_logit
    z_enc, t_enc, t_eval, t_dec, up_b, dn_b, extra = fn()
    ce = z_enc >= t_logit
    err = np.abs(z_enc - lp)
    test_flips = int((cp[te] != ce[te]).sum())
    all_flips = int((cp != ce).sum())
    auroc_p = float(roc_auc_score(y[te], lp[te]))
    auroc_e = float(roc_auc_score(y[te], z_enc[te]))
    ms_per_sample = 1000.0 * (t_enc + t_eval + t_dec) / len(y)

    pd.DataFrame({
        "id": sid, "split": sp, "y": y,
        "logit_plain": lp, "logit_enc": z_enc, "abs_err": err,
        "pred_plain": cp.astype(int), "pred_enc": ce.astype(int),
        "flip": (cp != ce).astype(int),
    }).to_csv(RAW_DIR / f"tier1_{task_name}_{sch_name}.csv", index=False)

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
    print(f"  [{task_name} | {sch_name}] test_flips={test_flips}, max_err={row['test_err_max']:.2e}, "
          f"ms/sample={ms_per_sample:.3f}, auroc={auroc_e:.4f}")


def main():
    run_a7_hybrid_and_e2e_check()

    ckks_cc, ckks_kp, _, _ = make_ckks_context("standard")
    bfv_cc, bfv_kp, _, _ = make_bfv_context("precise_tuned")
    bgv_cc, bgv_kp, _, _ = make_bgv_context("precise")
    bfv_t = BFV_PRESETS["precise_tuned"]["t"]
    bgv_t = BGV_PRESETS["precise"]["t"]

    summary_rows = []

    print("\n=== [A2+A3+C1] Remaining MIMIC LR Configs ===")
    for tag in ("mimic3_12x10_los7", "mimic3_12x5_los7", "mimic4_12x5_los7"):
        z = np.load(ROOT / f"ckks-private-inference/tabular_mimic/models/eval_lr_{tag}.npz", allow_pickle=True)
        W = json.load(open(ROOT / f"ckks-private-inference/tabular_mimic/models/lr_full_{tag}.json"))
        F, y, sp, lp, sid = z["F"], z["y"], z["split"], z["logit"], z["stay_id"]
        for sch, fn in [
            ("CKKS_standard", lambda F=F, W=W: eval_batched_lr_ckks(ckks_cc, ckks_kp, F, W["w"], W["b"])),
            ("BFV_precise_tuned", lambda F=F, W=W: eval_batched_lr_int(bfv_cc, bfv_kp, F, W["w"], W["b"], 64, 64, bfv_t)),
            ("BGV_precise", lambda F=F, W=W: eval_batched_lr_int(bgv_cc, bgv_kp, F, W["w"], W["b"], 32, 32, bgv_t)),
        ]:
            record_run(summary_rows, f"{tag}_lr", sch, y, sp, lp, sid, W["threshold"], fn)

    print("\n=== [A2+A3+C1] Batched CNN (MIMIC-III/IV + Malaria 28x28) ===")
    for tag in ("mimic3_12x10_los7", "mimic3_12x5_los7", "mimic4_12x10_los7", "mimic4_12x5_los7"):
        z = np.load(ROOT / f"ckks-private-inference/tabular_mimic/models/eval_{tag}.npz", allow_pickle=True)
        W = json.load(open(ROOT / f"ckks-private-inference/tabular_mimic/models/cnn_{tag}.json"))
        X, S, y, sp, lp, sid = z["X"], z["S"], z["y"], z["split"], z["logit"], z["stay_id"]
        for sch, fn in [
            ("CKKS_standard", lambda X=X, S=S, W=W: eval_batched_cnn_ckks(ckks_cc, ckks_kp, X, W, S=S, stride=1, is_mimic=True)),
            ("BFV_precise_tuned", lambda X=X, S=S, W=W: eval_batched_cnn_int(bfv_cc, bfv_kp, X, W, 32, 32, bfv_t, S=S, stride=1, is_mimic=True)),
            ("BGV_precise", lambda X=X, S=S, W=W: eval_batched_cnn_int(bgv_cc, bgv_kp, X, W, 16, 16, bgv_t, S=S, stride=1, is_mimic=True)),
        ]:
            record_run(summary_rows, f"{tag}_cnn", sch, y, sp, lp, sid, W["threshold"], fn)

    # Malaria 28x28 Batched CNN (verifies O2 wrap-around = 0 under tuned BFV!)
    mz = np.load(ROOT / "ckks-private-inference/image_malaria/models/eval_malaria_28.npz", allow_pickle=True)
    mW = json.load(open(ROOT / "ckks-private-inference/image_malaria/models/cnn_malaria_28.json"))
    X_m, y_m, sp_m, lp_m, sid_m = mz["X"], mz["y"], mz["split"], mz["logit_cnn"], mz["sid"]
    for sch, fn in [
        ("CKKS_standard", lambda: eval_batched_cnn_ckks(ckks_cc, ckks_kp, X_m, mW, stride=3, is_mimic=False)),
        ("BFV_precise_tuned", lambda: eval_batched_cnn_int(bfv_cc, bfv_kp, X_m, mW, 32, 32, bfv_t, stride=3, is_mimic=False)),
        ("BGV_precise", lambda: eval_batched_cnn_int(bgv_cc, bgv_kp, X_m, mW, 16, 16, bgv_t, stride=3, is_mimic=False)),
    ]:
        record_run(summary_rows, "malaria_28_cnn", sch, y_m, sp_m, lp_m, sid_m, mW["threshold"], fn)

    json.dump(summary_rows, open(PROC_DIR / "tier1_part2_summary.json", "w"), indent=2)
    pd.DataFrame(summary_rows).to_csv(PROC_DIR / "tier1_part2_summary.csv", index=False)
    print("\nTier-1 Part 2 complete!")


if __name__ == "__main__":
    main()
