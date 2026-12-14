# 3-Way Homomorphic Encryption Benchmark: CKKS vs. BFV vs. Hybrid (CKKS + TFHE PBS)

Comparative experimental report across all three project contributions:
1. **Contribution 1 — Clinical Tabular Time-Series**: MIMIC-IV (35,794 stays; 5,369 test) and MIMIC-III (22,536 stays; 3,380 test) for $\text{LOS} > 7$ days (`12x10` and `12x5` grids; Hybrid CNN + static branch and Full-Feature LR).
2. **Contribution 2 — Pathology Cell Images**: NIH Malaria (27,558 images; 4,079 test) using 457-param CNN and 785-param LR (including encrypted sigmoid approximations).
3. **Contribution 3 — SIMD Batching & Encrypted Thresholding**: Feature-major SIMD batching and server-side encrypted decision evaluation.

---

## Executive Summary

| Dimension | Pure CKKS (`ckks-private-inference`) | Pure BFV (`bfv-interference`) | Hybrid CKKS + TFHE (`hybrid-inteference`) |
|---|---|---|---|
| **Arithmetic Model** | Approximate fixed-point (`rescale`) | Exact quantized integer (no `rescale`) | CKKS linear/conv + TFHE PBS non-linear |
| **Depth-1 / Depth-3 Fidelity (MIMIC & Malaria)** | **Best** (`0` test flips on `precise`) | **Near-identical AUROC** ($\Delta \le 0.003$), small quantization flips | **Best** (`0` test flips on `precise`) |
| **Encrypted Sigmoid (Malaria LR)** | Poly deg-3/5 (`240` / `96` uncal. test flips) | Overflows `plain_modulus` (`47.36%` acc) | **TFHE PBS Sigmoid**: `0.8067` AUROC, **`5` flips**, `18.4 ms/img` |
| **Encrypted Thresholding (Malaria CNN, Test)** | `0` flips (`deep`), **only `0.1%` saturation** (leaks score magnitude); `p95` gives `23.0%` sat. & `18` flips | Overflows / rounds FC weights (`47.36%` acc, `0%` sat.) | **`0` overflow**, **`100.0%` saturation** (`±1`), **`19` flips batched (`6.1 ms/img`)** |
| **Required Ring Size for Thresholding** | `deep` ($N=16384$) / `deeper` ($N=32768$) | `deep` ($N=32768$) | **`standard` ($N=8192$)** |

---

## Contribution 1: Clinical Tabular Time-Series (MIMIC-III & MIMIC-IV, Test Split)

### 1A. `precise` Preset (Held-Out Test Split: `n=5,369` MIMIC-IV, `n=3,380` MIMIC-III)

| Dataset & Grid | Model | CKKS AUROC / Flips | BFV AUROC / Flips | Hybrid AUROC / Flips |
|---|---|---|---|---|
| **MIMIC-IV `12x10`** | CNN | **0.7852** / **0** | 0.7850 / 36 | **0.7852** / **0** |
| **MIMIC-IV `12x10`** | LR | **0.7741** / 1 | 0.7738 / 52 | **0.7741** / **0** |
| **MIMIC-IV `12x5`** | CNN | **0.7049** / **0** | 0.7046 / 21 | **0.7049** / **0** |
| **MIMIC-IV `12x5`** | LR | **0.6874** / **0** | 0.6872 / 41 | **0.6874** / **0** |
| **MIMIC-III `12x10`** | CNN | **0.6924** / **0** | 0.6922 / 19 | **0.6924** / **0** |
| **MIMIC-III `12x10`** | LR | 0.6853 / **0** | **0.6863** / 34 | 0.6853 / **0** |
| **MIMIC-III `12x5`** | CNN | 0.6417 / **0** | **0.6419** / 23 | 0.6417 / **0** |
| **MIMIC-III `12x5`** | LR | **0.6370** / **0** | 0.6364 / 30 | **0.6370** / **0** |

### 1B. `standard` Preset & Hybrid TFHE Encrypted Decision (`--tfhe-decision`, Full Cohort)

* Under `standard` ($N=8192$), CKKS and Hybrid match AUROC within `0.0001` (`7–21` test flips on CNN, `5–20` on LR), while BFV (`scale=32`) incurs `73–231` test flips from coarser integer quantization.
* **Hybrid `--tfhe-decision` (`standard` $N=8192$ + TFHE PBS, all patients)** achieves **`100.0%` saturation (`1.000`)** with minimal flips and low latency:
  * **MIMIC-IV `12x10` CNN:** `74.66% → 74.61%` acc (`48 / 35,794` flips), `46.5 ms/patient`
  * **MIMIC-IV `12x10` LR:** `71.44% → 71.30%` acc (`112 / 35,794` flips), `10.4 ms/patient`
  * **MIMIC-III `12x10` CNN:** `58.76% → 58.59%` acc (`88 / 22,536` flips), `53.8 ms/patient`
  * **MIMIC-III `12x10` LR:** `69.90% → 69.74%` acc (`86 / 22,536` flips), `10.0 ms/patient`

---

## Contribution 2: Pathology Cell Images (NIH Malaria, Held-Out Test Split `n = 4,079`)

| Model & Evaluation | Scheme & Preset | Test AUROC | Test Acc | Test Flips | Wall Latency (ms/img) |
|---|---|---|---|---|---|
| **CNN (exact logit)** | CKKS (`precise`) | **0.8568** | **77.96%** | **0** | 79.4 |
| **CNN (exact logit)** | BFV (`precise`, batched) | 0.8561 | 77.94% | 61 | **8.9** |
| **CNN (exact logit)** | Hybrid (`precise`) | **0.8568** | **77.96%** | **0** | 89.7 |
| **CNN (exact logit)** | CKKS (`standard`) | 0.8568 | 77.91% | 2 | 21.9 |
| **CNN (exact logit)** | BFV (`standard`, batched) | 0.8545 | 77.79% | 157 | **2.9** |
| **CNN (exact logit)** | Hybrid (`standard`) | **0.8569** | 77.89% | 3 | 23.5 |
| **LR (exact logit)** | CKKS (`precise`) | **0.8066** | **67.64%** | **0** | 42.1 |
| **LR (exact logit)** | BFV (`precise`) | 0.8054 | 65.95% | 113 | 168.8 |
| **LR (exact logit)** | Hybrid (`precise`) | **0.8066** | **67.64%** | **0** | 52.1 |
| **LR + Sigmoid** | CKKS (`poly=3`, `standard`) | 0.8066 | 64.26% | 240 | **14.3** |
| **LR + Sigmoid** | CKKS (`poly=5`, `precise`) | 0.8066 | 66.27% | 96 | 49.1 |
| **LR + Sigmoid** | BFV (`poly=3` / `poly=5`) | 0.4971 / 0.5022 | 47.36% | 3,267 *(overflow)* | 197.0 / 1,505.5 |
| **LR + Sigmoid** | **Hybrid (`--tfhe-sigmoid`, `standard`)** | **0.8067** | **67.66%** | **5** | **18.4** |

> [!IMPORTANT]
> **Key Finding (Contribution 2):** Without `rescale`, BFV cannot evaluate degree-3/degree-5 sigmoid polynomials at standard quantization scales without overflowing `plain_modulus`. Hybrid CKKS+TFHE evaluates the exact logistic sigmoid via TFHE PBS at `standard` ring size ($N=8192$), cutting uncalibrated test flips from **240** (CKKS `poly=3`) and **96** (CKKS `poly=5`) down to **5**.

---

## Contribution 3: SIMD Batching & Encrypted Threshold Decision (Malaria, `n = 4,079` Test / `27,558` All)

### 3A. Feature-Major SIMD Batching (Logit / Sigmoid Evaluation)

| Configuration | CKKS | BFV | Hybrid (CKKS + TFHE) |
|---|---|---|---|
| **CNN (`standard`)** | **3.4 ms/img**, `0` flips ($B=4096$) | 4.7 ms/img, `157` flips ($B=8192$) | 4.6 ms/img, **`0` flips** ($B=4096$) |
| **LR (`standard`, exact)** | **1.0 ms/img**, `0` flips ($B=4096$) | 1.3 ms/img, `572` flips ($B=8192$) | 1.8 ms/img, **`0` flips** ($B=4096$) |
| **LR (`precise`, exact)** | **1.3 ms/img**, `0` flips ($B=8192$) | 1.8 ms/img, `113` flips ($B=16384$) | 2.2 ms/img, **`0` flips** ($B=8192$) |
| **LR + Sigmoid (`standard`)** | `poly=3`: **1.0 ms/img**, `240` flips | `poly=3` (`precise`): overflow (`3,267` flips) | **TFHE PBS**: **1.8 ms/img**, **`7` flips** |

### 3B. Encrypted Threshold Decision (Server-Side Classification)

| Method | Scheme & Preset | Test Acc (Plain → Enc) | Test Flips | Saturation ($\ge 0.9$) | Overflow | Wall Latency (ms/img) |
|---|---|---|---|---|---|---|
| **Per-patient CNN** | CKKS (`deep`, 2 iters) | 77.96% → **77.96%** | **0** | 0.1% (`0.001`) | 0 | 195.7 |
| **Per-patient CNN** | BFV (`deep`, 1 iter) | 77.96% → 47.36% | 2,488 | 0.0% (`0.000`) | 0 *(underflow/zeroing)* | 308.1 |
| **Per-patient CNN** | **Hybrid (`standard` + TFHE PBS)** | 77.96% → **77.47%** | 100 | **100.0% (`1.000`)** | **0** | **33.5** |
| **Per-patient LR** | CKKS (`deep`, 2 iters) | 67.64% → **67.64%** | **0** | 0.9% (`0.009`) | 0 | 119.8 |
| **Per-patient LR** | BFV (`deep`, 1 iter) | 67.64% → 52.64% | 812 | 0.0% (`0.000`) | 0 | 1,447.4 |
| **Per-patient LR** | **Hybrid (`standard` + TFHE PBS)** | 67.64% → **67.49%** | 24 | **100.0% (`1.000`)** | **0** | **25.8** |
| **Batched CNN** | CKKS (`deep`, `100%` scale) | 77.96% → **77.96%** | **0** | 0.1% (`0.001`) | 0 | 7.8 |
| **Batched CNN** | CKKS (`deep`, `95%` scale) | 77.96% → 77.57% | 18 | 23.0% (`0.230`) | 281 | 7.7 |
| **Batched CNN** | BFV (`deep`, `95%` scale, 1 iter) | 77.96% → 51.95% | 1,645 | 10.9% (`0.109`) | 281 | 47.4 |
| **Batched CNN** | **Hybrid (`standard` + TFHE PBS)** | 77.96% → **77.94%** | 19 | **100.0% (`1.000`)** | **0** | **6.1** |

> [!TIP]
> **Takeaway for the Paper:** Pure CKKS faces a privacy-vs-accuracy dilemma in encrypted thresholding (safe `100%` scaling leaves `99.9%` of outputs unsaturated, leaking score magnitude; aggressive `95%` scaling causes `281` overflows). Pure BFV hits a quantization-vs-overflow wall without `rescale`. **Hybrid CKKS+TFHE** resolves both: it keeps CKKS at `standard` depth ($N=8192$) and achieves **100% saturation (`±1`)**, **0 overflows**, and **6.1 ms/img** batched throughput.
