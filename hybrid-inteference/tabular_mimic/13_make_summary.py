"""Step 13: collect every Hybrid MIMIC report into reports/SUMMARY.md + summary.csv"""
import csv
import json
import config as C


def main():
    hyb = [json.load(open(f)) for f in sorted(C.REPORT.glob("hybrid_*.json"))]
    f = lambda x, n=4: "-" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))
    md = ["# Summary - Hybrid (CKKS + TFHE PBS) private inference (MIMIC tabular)", ""]
    if hyb:
        md += ["| tag | model | preset | tfhe_decision | split | n | AUROC enc | acc enc | flips | s/patient |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for r in hyb:
            md.append(f"| {r['tag']} | {r.get('model', 'cnn')} | {r['preset']} | {r.get('tfhe_decision', False)} | {r['split']} | {r['n']} | "
                      f"{f(r.get('auroc_enc'))} | {f(r.get('acc_enc'))} | {r['class_flips']} | {f(r.get('sec_per_patient_wall'), 3)} |")
    (C.REPORT / "SUMMARY.md").write_text("\n".join(md), encoding="utf-8")
    if hyb:
        rows = [{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in hyb]
        cols = sorted({k for r in rows for k in r})
        with open(C.REPORT / "summary.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    print("\n".join(md))


if __name__ == "__main__":
    main()
