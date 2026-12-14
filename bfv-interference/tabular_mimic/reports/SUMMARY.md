# Summary - BFV private inference (MIMIC tabular)

| tag | model | preset | split | n | AUROC plain | AUROC enc | max logit err | flips | s/patient |
|---|---|---|---|---|---|---|---|---|---|
| mimic3_12x10_los7 | lr_full | precise | all | 22536 | 0.7003 | 0.7004 | 1.40e-01 | 221 | 0.089 |
| mimic3_12x10_los7 | lr_full | standard | all | 22536 | 0.7003 | 0.6974 | 6.54e-01 | 926 | 0.016 |
| mimic3_12x5_los7 | lr_full | precise | all | 22536 | 0.6467 | 0.6464 | 1.01e-01 | 230 | 0.077 |
| mimic3_12x5_los7 | lr_full | standard | all | 22536 | 0.6467 | 0.6451 | 4.20e-01 | 916 | 0.016 |
| mimic4_12x10_los7 | lr_full | precise | all | 35794 | 0.7698 | 0.7694 | 4.36e-01 | 333 | 0.120 |
| mimic4_12x10_los7 | lr_full | standard | all | 35794 | 0.7698 | 0.7680 | 2.37e+00 | 1510 | 0.020 |
| mimic4_12x5_los7 | lr_full | precise | all | 35794 | 0.6860 | 0.6860 | 6.39e-01 | 319 | 0.136 |
| mimic4_12x5_los7 | lr_full | standard | all | 35794 | 0.6860 | 0.6840 | 2.17e+00 | 1499 | 0.022 |
| mimic3_12x10_los7 | cnn | precise | all | 22536 | 0.7210 | 0.7207 | 3.30e-01 | 157 | 0.001 |
| mimic3_12x10_los7 | cnn | standard | all | 22536 | 0.7210 | 0.7198 | 1.89e+00 | 713 | 0.000 |
| mimic3_12x5_los7 | cnn | precise | all | 22536 | 0.6609 | 0.6610 | 2.48e-01 | 127 | 0.001 |
| mimic3_12x5_los7 | cnn | standard | all | 22536 | 0.6609 | 0.6608 | 1.38e+00 | 540 | 0.000 |
| mimic4_12x10_los7 | cnn | precise | all | 35794 | 0.7815 | 0.7813 | 8.21e-01 | 205 | 0.001 |
| mimic4_12x10_los7 | cnn | standard | all | 35794 | 0.7815 | 0.7783 | 2.60e+00 | 927 | 0.000 |
| mimic4_12x5_los7 | cnn | precise | all | 35794 | 0.7096 | 0.7095 | 1.74e-01 | 178 | 0.001 |
| mimic4_12x5_los7 | cnn | standard | all | 35794 | 0.7096 | 0.7091 | 7.54e-01 | 778 | 0.000 |