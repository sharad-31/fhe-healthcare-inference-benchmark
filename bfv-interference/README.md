# BFV Private Inference Benchmark (`bfv-interference`)

Exact-integer quantized homomorphic inference using **BFV** (TenSEAL / Microsoft SEAL) across all three contributions of the project, designed for direct comparison with `ckks-private-inference`.

## Key Differences from CKKS
- **Exact integer arithmetic** (fixed-point quantization with `scale_x`, `scale_w`) — zero runtime approximation noise, only pre-encryption quantization error.
- **$N$ full SIMD slots** (8,192 / 16,384 / 32,768) vs. CKKS's $N/2$ slots.
- **No rescaling**: multiplication squares the scale factor, making deep circuits (like iterative sign polynomials) sensitive to `plain_modulus` bit-width.

## Quick Start
Pre-trained models and evaluation `.npz` files are automatically loaded from `../ckks-private-inference/*/models` (read-only) if local `models/` is empty.

### Contribution 1: Clinical Tabular (MIMIC-III / MIMIC-IV)
```powershell
cd tabular_mimic
python 12_bfv_cnn_inference.py --dataset mimic4 --grid 12x10 --preset precise --workers 4
python 12b_bfv_tabular_lr.py --dataset mimic4 --grid 12x10 --preset precise --workers 4
python 13_make_summary.py
```

### Contribution 2: Pathology Cell Images (NIH Malaria)
```powershell
cd image_malaria
python 12_bfv_inference.py --model cnn --preset precise --workers 4
python 12_bfv_inference.py --model lr --poly 0 --preset standard --workers 4
python 12_bfv_inference.py --model lr --poly 3 --preset deep --workers 4
```

### Contribution 3: SIMD Batching & Encrypted Thresholding
```powershell
cd image_malaria
python 15_bfv_batch.py --model cnn --preset standard --workers 2
python 15_bfv_batch.py --model lr --preset standard --workers 2
python 14_bfv_threshold.py --model lr --preset deep --iters 1 --workers 4
python 13_make_summary.py
```
