# Hybrid (CKKS + TFHE/LWE) Private Inference Benchmark (`hybrid-inteference`)

Hybrid homomorphic inference combining **CKKS** (TenSEAL / Microsoft SEAL) for fast SIMD linear/convolutional layers with **TFHE/LWE Programmable Bootstrapping (PBS)** for exact non-linear evaluation (exact sigmoid & exact threshold sign) across all three contributions of the project.

## Key Differences from Pure CKKS
- **Standard-depth CKKS only** (`N=8192`): Even for encrypted thresholding (`--decision`), CKKS never needs `deep` (`N=16384`) or `deeper` (`N=32768`) presets.
- **Exact non-linearities via TFHE PBS**: Replaces polynomial sigmoid and iterative sign polynomials with negacyclic LUT Programmable Bootstrapping (`0` overflow, `100%` saturation to `±1`).
- **Explicit switching cost**: Measures CKKS evaluation time separately from CKKS→LWE extraction + TFHE PBS time (`cpu_ms_per_patient_switch_pbs`).

## Quick Start
Pre-trained models and evaluation `.npz` files are automatically loaded from `../ckks-private-inference/*/models` (read-only) if local `models/` is empty.

### Contribution 1: Clinical Tabular (MIMIC-III / MIMIC-IV)
```powershell
cd tabular_mimic
python 12_hybrid_cnn_inference.py --dataset mimic4 --grid 12x10 --preset standard --workers 4
python 12_hybrid_cnn_inference.py --dataset mimic4 --grid 12x10 --preset standard --tfhe-decision --workers 4
python 12b_hybrid_tabular_lr.py --dataset mimic4 --grid 12x10 --preset standard --tfhe-decision --workers 4
python 13_make_summary.py
```

### Contribution 2: Pathology Cell Images (NIH Malaria)
```powershell
cd image_malaria
python 12_hybrid_inference.py --model cnn --preset standard --workers 4
python 12_hybrid_inference.py --model lr --tfhe-sigmoid --preset standard --workers 4
```

### Contribution 3: SIMD Batching & Exact TFHE Thresholding
```powershell
cd image_malaria
python 14_hybrid_threshold.py --model cnn --preset standard --workers 4
python 15_hybrid_batch.py --model cnn --preset standard --decision --workers 2
python 13_make_summary.py
```
