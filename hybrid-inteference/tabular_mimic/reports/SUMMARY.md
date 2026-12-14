# Summary - Hybrid (CKKS + TFHE PBS) private inference (MIMIC tabular)

| tag | model | preset | tfhe_decision | split | n | AUROC enc | acc enc | flips | s/patient |
|---|---|---|---|---|---|---|---|---|---|
| mimic3_12x10_los7 | lr_full | precise | False | all | 22536 | 0.7003 | 0.6990 | 0 | 0.031 |
| mimic3_12x10_los7 | lr_full | standard | False | all | 22536 | 0.7003 | 0.6993 | 35 | 0.010 |
| mimic3_12x10_los7 | lr_full | standard | True | all | 22536 | - | 0.6974 | 86 | 0.010 |
| mimic3_12x5_los7 | lr_full | precise | False | all | 22536 | 0.6467 | 0.5821 | 0 | 0.031 |
| mimic3_12x5_los7 | lr_full | standard | False | all | 22536 | 0.6467 | 0.5824 | 51 | 0.010 |
| mimic3_12x5_los7 | lr_full | standard | True | all | 22536 | - | 0.5784 | 168 | 0.010 |
| mimic4_12x10_los7 | lr_full | precise | False | all | 35794 | 0.7698 | 0.7144 | 0 | 0.033 |
| mimic4_12x10_los7 | lr_full | standard | False | all | 35794 | 0.7698 | 0.7150 | 46 | 0.010 |
| mimic4_12x10_los7 | lr_full | standard | True | all | 35794 | - | 0.7130 | 112 | 0.010 |
| mimic4_12x5_los7 | lr_full | precise | False | all | 35794 | 0.6860 | 0.6711 | 1 | 0.058 |
| mimic4_12x5_los7 | lr_full | standard | False | all | 35794 | 0.6860 | 0.6706 | 85 | 0.013 |
| mimic4_12x5_los7 | lr_full | standard | True | all | 35794 | - | 0.6685 | 213 | 0.013 |
| mimic3_12x10_los7 | cnn | precise | False | all | 22536 | 0.7210 | 0.5876 | 0 | 0.168 |
| mimic3_12x10_los7 | cnn | standard | False | all | 22536 | 0.7210 | 0.5879 | 61 | 0.049 |
| mimic3_12x10_los7 | cnn | standard | True | all | 22536 | - | 0.5859 | 88 | 0.054 |
| mimic3_12x5_los7 | cnn | precise | False | all | 22536 | 0.6609 | 0.5903 | 0 | 0.128 |
| mimic3_12x5_los7 | cnn | standard | False | all | 22536 | 0.6608 | 0.5913 | 97 | 0.033 |
| mimic3_12x5_los7 | cnn | standard | True | all | 22536 | - | 0.5881 | 129 | 0.033 |
| mimic4_12x10_los7 | cnn | precise | False | all | 35794 | 0.7815 | 0.7467 | 1 | 0.154 |
| mimic4_12x10_los7 | cnn | standard | False | all | 35794 | 0.7815 | 0.7464 | 37 | 0.048 |
| mimic4_12x10_los7 | cnn | standard | True | all | 35794 | - | 0.7461 | 48 | 0.046 |
| mimic4_12x5_los7 | cnn | precise | False | all | 35794 | 0.7096 | 0.6386 | 0 | 0.132 |
| mimic4_12x5_los7 | cnn | standard | False | all | 35794 | 0.7095 | 0.6382 | 151 | 0.041 |
| mimic4_12x5_los7 | cnn | standard | True | all | 35794 | - | 0.6370 | 123 | 0.042 |