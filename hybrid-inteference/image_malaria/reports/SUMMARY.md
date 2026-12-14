# Summary - Hybrid (CKKS + TFHE PBS) private inference on images (malaria)

## Encrypted inference (step 12)

| model | tfhe_sigmoid | preset | split | AUROC plain | AUROC enc | acc plain | acc enc | mean err | flips | s/patient |
|---|---|---|---|---|---|---|---|---|---|---|
| cnn | False | precise | all (n=27558) | 0.8318 | 0.8318 | 0.7532 | 0.7532 | 1.63e-05 | 0 | 0.090 |
| cnn | False | standard | all (n=27558) | 0.8318 | 0.8318 | 0.7532 | 0.7531 | 4.58e-03 | 28 | 0.023 |
| lr | False | precise | all (n=27558) | 0.7361 | 0.7361 | 0.6316 | 0.6316 | 6.52e-06 | 0 | 0.052 |
| lr | False | standard | all (n=27558) | 0.7361 | 0.7361 | 0.6316 | 0.6313 | 3.38e-03 | 26 | 0.019 |
| lr | True | precise | all (n=27558) | 0.7361 | 0.7361 | 0.6316 | 0.6324 | 8.64e-04 | 46 | 0.058 |
| lr | True | standard | all (n=27558) | 0.7361 | 0.7361 | 0.6316 | 0.6322 | 1.07e-03 | 50 | 0.018 |

## SIMD batching + TFHE PBS (step 15)

| model | preset | decision | patients | batch | wall s/patient | CKKS ms/pt | TFHE PBS ms/pt | flips |
|---|---|---|---|---|---|---|---|---|
| cnn | standard | True | 27558 | 4096 | 0.00608 | 8.32 | 0.07 | 182 |
| cnn | precise | False | 27558 | 8192 | 0.00754 | 11.96 | 0.00 | 0 |
| cnn | standard | False | 27558 | 4096 | 0.00465 | 6.21 | 0.00 | 0 |
| lr | precise | False | 27558 | 8192 | 0.00221 | 0.75 | 0.00 | 0 |
| lr | standard | False | 27558 | 4096 | 0.00176 | 0.49 | 0.00 | 0 |
| lr | standard | False | 27558 | 4096 | 0.00184 | 0.48 | 0.08 | 50 |

## Encrypted threshold decision via TFHE PBS (step 14)

| model | preset | patients | flips | acc plain | acc enc | saturated (>=0.9) | overflow |
|---|---|---|---|---|---|---|---|
| cnn | standard | 4079 | 100 | 0.7796 | 0.7747 | 1.000 | 0 |
| lr | standard | 4079 | 24 | 0.6764 | 0.6749 | 1.000 | 0 |
