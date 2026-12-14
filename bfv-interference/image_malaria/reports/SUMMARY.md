# Summary - BFV private inference on images (malaria)

## Encrypted inference (step 12)

| model | poly | preset | split | AUROC plain | AUROC enc | acc plain | acc enc | mean err | max err | flips | s/patient |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cnn | 0 | precise | all (n=27558) | 0.8318 | 0.8312 | 0.7532 | 0.7542 | 6.01e-02 | 3.23e+01 | 452 | 0.009 |
| cnn | 0 | standard | all (n=27558) | 0.8318 | 0.8304 | 0.7532 | 0.7478 | 1.73e-01 | 3.15e+01 | 1231 | 0.003 |
| lr | 3 | precise | all (n=27558) | 0.7361 | 0.5000 | 0.6316 | 0.5000 | 5.09e-01 | 1.00e+00 | 21352 | 0.197 |
| lr | 5 | deep | all (n=27558) | 0.7361 | 0.5060 | 0.6316 | 0.5000 | 5.09e-01 | 1.02e+00 | 21352 | 1.505 |
| lr | 0 | precise | all (n=27558) | 0.7361 | 0.7357 | 0.6316 | 0.6169 | 9.09e-02 | 2.40e-01 | 949 | 0.169 |
| lr | 0 | standard | all (n=27558) | 0.7361 | 0.7304 | 0.6316 | 0.6666 | 4.40e-01 | 1.16e+00 | 5640 | 0.023 |

## SIMD batching (step 15)

| model | preset | decision | patients | batch | wall s/patient | CPU ms/patient | upload MB/patient | AUROC enc | flips |
|---|---|---|---|---|---|---|---|---|---|
| cnn | deep | True | 27558 | 32768 | 0.04740 | 46.88 | 0.2107 | - | 12984 |
| cnn | deep | False | 27558 | 32768 | 0.03922 | 38.80 | 0.2107 | 0.8306 | 1222 |
| cnn | standard | False | 27558 | 8192 | 0.00472 | 8.05 | 0.0492 | 0.8304 | 1231 |
| lr | precise | False | 27558 | 16384 | 0.00195 | 2.82 | 0.1039 | 0.5000 | 21352 |
| lr | precise | False | 27558 | 16384 | 0.00177 | 2.62 | 0.1039 | 0.7357 | 949 |
| lr | standard | False | 27558 | 8192 | 0.00125 | 2.00 | 0.0492 | 0.7304 | 5640 |

## Encrypted threshold decision (step 14)

| model | preset | sign iters | patients | flips | acc plain | acc enc | saturated (>=0.9) |
|---|---|---|---|---|---|---|---|
| cnn | deep | 1 | 4079 | 2488 | 0.7796 | 0.4736 | 0.000 |
| lr | deep | 1 | 4079 | 812 | 0.6764 | 0.5264 | 0.000 |
