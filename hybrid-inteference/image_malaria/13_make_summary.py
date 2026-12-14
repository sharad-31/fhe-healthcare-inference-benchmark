"""Step 13: collect every Hybrid (CKKS + TFHE) image report into reports/SUMMARY.md and summary.csv"""
import csv
import json
import config as C


def load(pat):
    out = []
    for f in sorted(C.REPORT.glob(pat)):
        r = json.load(open(f))
        r["_file"] = f.name
        out.append(r)
    return out


def fm(x, n=4):
    return "-" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))


def main():
    hyb, thr, bat = load("hybrid_*.json"), load("thr_*.json"), load("batch_*.json")
    md = [f"# Summary - Hybrid (CKKS + TFHE PBS) private inference on images ({C.DATASET})", ""]
    if hyb:
        md += ["## Encrypted inference (step 12)", "",
               "| model | tfhe_sigmoid | preset | split | AUROC plain | AUROC enc | acc plain | acc enc | mean err | flips | s/patient |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in hyb:
            md.append(f"| {r['model']} | {r['tfhe_sigmoid']} | {r['preset']} | {r['split']} (n={r['n']}) | {fm(r['auroc_plain'])} | {fm(r['auroc_enc'])} | "
                      f"{fm(r['acc_plain'])} | {fm(r['acc_enc'])} | {r['err_mean']:.2e} | {r['class_flips']} | {fm(r['sec_per_patient_wall'], 3)} |")
        md.append("")
    if bat:
        md += ["## SIMD batching + TFHE PBS (step 15)", "",
               "| model | preset | decision | patients | batch | wall s/patient | CKKS ms/pt | TFHE PBS ms/pt | flips |",
               "|---|---|---|---|---|---|---|---|---|"]
        for r in bat:
            md.append(f"| {r['model']} | {r['preset']} | {r['decision']} | {r['n']} | {r['batch_size']} | {r['sec_per_patient_wall']:.5f} | "
                      f"{r['cpu_ms_per_patient_eval_ckks']:.2f} | {r['cpu_ms_per_patient_switch_pbs']:.2f} | {r['class_flips']} |")
        md.append("")
    if thr:
        md += ["## Encrypted threshold decision via TFHE PBS (step 14)", "",
               "| model | preset | patients | flips | acc plain | acc enc | saturated (>=0.9) | overflow |",
               "|---|---|---|---|---|---|---|---|"]
        for r in thr:
            md.append(f"| {r['model']} | {r['preset']} | {r['n']} | {r['class_flips']} | {fm(r['acc_plain'])} | {fm(r['acc_enc'])} | {fm(r['saturated_fraction'], 3)} | {r['n_overflow']} |")
        md.append("")
    (C.REPORT / "SUMMARY.md").write_text("\n".join(md), encoding="utf-8")
    rows = [dict(kind="hybrid", **{k: v for k, v in r.items() if not isinstance(v, (dict, list))}) for r in hyb] + \
           [dict(kind="batch", **{k: v for k, v in r.items() if not isinstance(v, (dict, list))}) for r in bat] + \
           [dict(kind="threshold", **{k: v for k, v in r.items() if not isinstance(v, (dict, list))}) for r in thr]
    if rows:
        cols = sorted({k for r in rows for k in r})
        with open(C.REPORT / "summary.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    print("\n".join(md))


if __name__ == "__main__":
    main()
