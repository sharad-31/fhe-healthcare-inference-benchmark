"""
Master Reproducibility Script:
Reads saved OpenFHE CSV/JSON outputs from results/processed/ and generates:
  - Publication figures in figures/
  - Reproducible LaTeX tables in tables/
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "results" / "processed"
FIGS = ROOT / "figures"
TABS = ROOT / "tables"
FIGS.mkdir(parents=True, exist_ok=True)
TABS.mkdir(parents=True, exist_ok=True)


def make_tables():
    # 1. Fidelity & Latency table from Tier-1 + Tier-1 Part 2
    p1 = PROC / "tier1_batched_lr_summary.csv"
    p2 = PROC / "tier1_part2_summary.csv"
    if p1.exists() and p2.exists():
        df = pd.concat([pd.read_csv(p1), pd.read_csv(p2)], ignore_index=True)
        df.to_csv(TABS / "openfhe_all_tasks_summary.csv", index=False)
        with open(TABS / "tab_openfhe_fidelity.tex", "w") as f:
            f.write("\\begin{table}[t]\n\\caption{Unified OpenFHE Batched Inference Across All 10 Clinical Tasks}\n")
            f.write("\\label{tab:openfhe_all}\n\\centering\\scriptsize\n")
            f.write("\\begin{tabular}{llrrrr}\n\\toprule\n")
            f.write("Task & Scheme & Test Flips & Max $|\\Delta z|$ & AUROC & ms/sample \\\\\n\\midrule\n")
            for _, r in df.iterrows():
                t_lbl = r["task"].replace("_", "\\_")
                s_lbl = r["scheme"].replace("_", "\\_")
                f.write(f"{t_lbl} & {s_lbl} & {int(r['test_flips'])} & {r['test_err_max']:.2e} & {r['test_auroc_enc']:.4f} & {r['ms_per_sample']:.3f} \\\\\n")
            f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    # 2. A7 Key Profiles table
    pk = PROC / "a7_key_profiles.csv"
    if pk.exists():
        dfk = pd.read_csv(pk)
        with open(TABS / "tab_openfhe_keys.tex", "w") as f:
            f.write("\\begin{table}[t]\n\\caption{OpenFHE Key Sizes and 128-Bit Security Verification}\n")
            f.write("\\label{tab:openfhe_keys}\n\\centering\\scriptsize\n")
            f.write("\\begin{tabular}{lrrrrr}\n\\toprule\n")
            f.write("Scheme & $N$ & $\\log_2 Q$ & PK (MB) & EvalMult (MB) & Rot/Sw (MB) \\\\\n\\midrule\n")
            for _, r in dfk.iterrows():
                s_lbl = str(r["scheme"]).replace("_", "\\_")
                f.write(f"{s_lbl} & {int(r['N'])} & {r['log2_Q']:.1f} & {r['pk_MB']:.2f} & {r['eval_mult_key_MB']:.2f} & {r['rot_key_MB']:.2f} \\\\\n")
            f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    # 3. A1 Hybrid Switching table
    pa1 = PROC / "a1_hybrid_openfhe_summary.csv"
    if pa1.exists():
        dfa1 = pd.read_csv(pa1)
        with open(TABS / "tab_openfhe_a1_hybrid.tex", "w") as f:
            f.write("\\begin{table}[t]\n\\caption{Genuine OpenFHE CKKS-to-FHEW Switching and Functional Bootstrapping (O4 Verification)}\n")
            f.write("\\label{tab:openfhe_a1}\n\\centering\\scriptsize\n")
            f.write("\\begin{tabular}{lrrrrr}\n\\toprule\n")
            f.write("Task ($n=256$) & Flips & In-Bin Flips & Switch (ms) & PBS Sign (ms) & PBS Sig (ms) \\\\\n\\midrule\n")
            for _, r in dfa1.iterrows():
                t_lbl = str(r["task"]).replace("_", "\\_")
                f.write(f"{t_lbl} & {int(r['flips_sign'])} & {int(r['flips_inside_threshold_bin'])}/{int(r['n_near_threshold_bin'])} & {r['switch_ms_per_sample']:.2f} & {r['boot_sign_ms_per_sample']:.1f} & {r['boot_sig_ms_per_sample']:.1f} \\\\\n")
            f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def make_figures():
    p1 = PROC / "tier1_batched_lr_summary.csv"
    p2 = PROC / "tier1_part2_summary.csv"
    if p1.exists() and p2.exists():
        df = pd.concat([pd.read_csv(p1), pd.read_csv(p2)], ignore_index=True)
        # Fig 1: Test Flips by Scheme across all 10 tasks
        piv = df.pivot(index="task", columns="scheme", values="test_flips")
        ax = piv.plot(kind="bar", figsize=(10, 4.5), rot=30)
        ax.set_ylabel("Test-Split Class Flips")
        ax.set_title("OpenFHE Batched Inference: Test-Split Class Flips (CKKS vs Tuned BFV vs BGV)")
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(FIGS / "fig_openfhe_flips.png", dpi=200)
        plt.close()

        # Fig 2: Batched ms/sample across tasks
        piv_t = df.pivot(index="task", columns="scheme", values="ms_per_sample")
        ax = piv_t.plot(kind="bar", figsize=(10, 4.5), rot=30)
        ax.set_ylabel("Amortized Latency (ms / sample)")
        ax.set_title("OpenFHE Feature-Major Batched Latency per Sample")
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(FIGS / "fig_openfhe_latency.png", dpi=200)
        plt.close()

    # Fig 3: O4 Threshold Bin Flips
    pa1 = PROC / "a1_hybrid_openfhe_summary.csv"
    if pa1.exists():
        dfa1 = pd.read_csv(pa1)
        x = np.arange(len(dfa1))
        w = 0.35
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        ax.bar(x - w/2, dfa1["flips_sign"], width=w, label="Total Sign Flips")
        ax.bar(x + w/2, dfa1["flips_inside_threshold_bin"], width=w, label="Flips Inside Threshold LUT Bin")
        ax.set_xticks(x)
        ax.set_xticklabels(dfa1["task"])
        ax.set_ylabel("Decision Flips (out of 256)")
        ax.set_title("O4 Verification: Hybrid Flips Occur Primarily Inside Threshold LUT Bin")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(FIGS / "fig_o4_threshold_flips.png", dpi=200)
        plt.close()


if __name__ == "__main__":
    make_tables()
    make_figures()
    print("Generated reproducible tables in tables/ and figures in figures/.")
