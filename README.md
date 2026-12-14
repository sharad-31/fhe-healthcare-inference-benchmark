# Exact, Approximate, and Hybrid Homomorphic Inference on Clinical Data

Research codebase and manuscripts comparing **BFV**, **CKKS**, and **Hybrid CKKS-to-FHEW scheme switching** (plus Phase 2 **BGV**) across **MIMIC-III**, **MIMIC-IV**, and **NIH Malaria** datasets.

## Repository Structure

```text
c:\minor_project\
├── openfhe_backend/           # Unified OpenFHE 1.6.1 backend (context.py, client_server.py)
├── scripts/                   # Core experiment & reproduction scripts
│   ├── a3_range_analysis.py           # A3 training-data range & O2 overflow analysis
│   ├── run_tier1_light.py             # A7 key profiling + batched LR (Malaria, MIMIC-IV)
│   ├── run_tier1_part2.py             # A7 E2E + remaining MIMIC LR + all batched CNNs
│   ├── run_tier2_poly_and_persample.py# C1/O3 poly sigmoid + A6 fair per-sample LR
│   ├── run_a1_hybrid_openfhe.py       # A1 genuine CKKS-to-FHEW switching & PBS (O4)
│   ├── c2_train_resnet20_cifar10.py   # C2 ResNet-20 CIFAR-10 GPU training
│   ├── c2_openfhe_resnet20_lite.py    # C2 OpenFHE bootstrapped CKKS ResNet-20 benchmark
│   └── reproduce_all.py               # Master script: regenerates figures/ & tables/
├── paper/
│   ├── refs.bib                       # 43 verified references + ePrint 2026/285
│   ├── JOURNAL_SELECTION.md           # C3 journal evaluation & recommendation
│   ├── arxiv_25p/main.{tex,pdf}       # Revised 13-page LaTeX paper (arXiv/journal track)
│   └── wahc_12p/main.{tex,pdf}        # 4-page ACM sigconf paper (WAHC 2027 track)
├── results/
│   ├── raw/                   # 32 per-sample CSVs across schemes & datasets
│   ├── intermediate/          # Range-analysis & ResNet-20 exported weights
│   └── processed/             # Summary CSVs & JSONs
├── figures/                   # Generated PNG plots
├── tables/                    # Generated LaTeX & CSV tables
├── tools/                     # Portable tectonic.exe LaTeX compiler
├── backups/                   # Pre-upgrade snapshots of original results & paper
├── bfv-interference/          # Original TenSEAL BFV baseline (preserved)
├── ckks-private-inference/    # Original TenSEAL CKKS baseline & trained models (preserved)
├── hybrid-inteference/        # Original TenSEAL CKKS + emulated bridge (preserved)
├── Paper and support material/# Original DOCX/PDF paper & build scripts (preserved)
├── PROJECT_AUDIT.md           # Codebase & experimental audit
├── TASK_TRACKER.md            # Phase 1 & Phase 2 task tracker
├── CHANGELOG.md               # Changes mapped to A1-A7, B1-B5, C1-C3
└── requirements.txt           # Python dependencies
```

## Quick Reproduction

```powershell
# Regenerate all figures and LaTeX tables from saved results
python scripts/reproduce_all.py

# Compile both LaTeX papers
cd paper\arxiv_25p; ..\..\tools\tectonic.exe main.tex
cd ..\wahc_12p; ..\..\tools\tectonic.exe main.tex
```

## Datasets & Trained Models
- **MIMIC-III & MIMIC-IV:** Credentialed PhysioNet datasets (excluded from public distribution per DUA). Pre-extracted evaluation `.npz` and trained `.json` weights reside in `ckks-private-inference/tabular_mimic/models/`.
- **NIH Malaria:** 27,558 single-cell images ($28\times 28$ grayscale); pre-extracted `.npz` and trained `.json` weights reside in `ckks-private-inference/image_malaria/models/`.

## Environment Setup

### Windows (Baseline TenSEAL / Analysis / Plotting)
```powershell
pip install -r requirements.txt
```

### WSL Ubuntu 24.04 (Unified OpenFHE Backend)
`openfhe` provides prebuilt Python wheels for Ubuntu 24.04 (`openfhe==1.6.1.0.24.4`):
```bash
python3 -m venv ~/.venvs/openfhe
source ~/.venvs/openfhe/bin/activate
pip install openfhe numpy pandas scipy scikit-learn psutil
```

## Client / Server Execution Model
In the unified OpenFHE pipeline:
- **Client** generates secret/public/evaluation/switching keys, serializes only public/evaluation/switching contexts to disk/buffer, encrypts inputs, and decrypts final ciphertexts.
- **Server** loads only the public evaluation context and plaintext model weights, executes encrypted inference (and CKKS-to-FHEW switching where enabled), and never accesses secret keys.
