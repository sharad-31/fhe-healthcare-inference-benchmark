"""Step 13: collect every BFV MIMIC report into reports/SUMMARY.md + summary.csv"""
import csv
import json
import config as C


def main():
    bfv = [json.load(open(f)) for f in sorted(C.REPORT.glob("bfv_*.json"))]
    f = lambda x, n=4: "-" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))
    md = ["# Summary - BFV private inference (MIMIC tabular)", ""]
    if bfv:
        md += ["| tag | model | preset | split | n | AUROC plain | AUROC enc | max logit err | flips | s/patient |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for r in bfv:
            md.append(f"| {r['tag']} | {r.get('model', 'cnn')} | {r['preset']} | {r['split']} | {r['n']} | "
                      f"{f(r['auroc_plain'])} | {f(r['auroc_enc'])} | {r['logit_err_max']:.2e} | {r['class_flips']} | {f(r.get('sec_per_patient_wall'), 3)} |")
    (C.REPORT / "SUMMARY.md").write_text("\n".join(md), encoding="utf-8")
    if bfv:
        rows = [{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in bfv]
        cols = sorted({k for r in rows for k in r})
        with open(C.REPORT / "summary.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    print("\n".join(md))


if __name__ == "__main__":
    main()
