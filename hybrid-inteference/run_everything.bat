@echo off
REM ============================================================
REM  FULL HYBRID (CKKS + TFHE PBS) PIPELINE - Comparable to CKKS 32 runs
REM  Run from: C:\minor_project\hybrid-inteference
REM ============================================================

echo ============================================================
echo  BLOCK 1: TABULAR - Hybrid CNN (MIMIC-4 + MIMIC-3, 12x10 + 12x5)
echo ============================================================
cd /d C:\minor_project\hybrid-inteference\tabular_mimic

python 12_hybrid_cnn_inference.py --dataset mimic4 --grid 12x10 --preset precise  --split all --workers 8
python 12_hybrid_cnn_inference.py --dataset mimic4 --grid 12x10 --preset standard --split all --workers 8
python 12_hybrid_cnn_inference.py --dataset mimic4 --grid 12x10 --preset standard --tfhe-decision --split all --workers 8
python 12_hybrid_cnn_inference.py --dataset mimic4 --grid 12x5  --preset precise  --split all --workers 8
python 12_hybrid_cnn_inference.py --dataset mimic4 --grid 12x5  --preset standard --split all --workers 8
python 12_hybrid_cnn_inference.py --dataset mimic4 --grid 12x5  --preset standard --tfhe-decision --split all --workers 8
python 12_hybrid_cnn_inference.py --dataset mimic3 --grid 12x10 --preset precise  --split all --workers 8
python 12_hybrid_cnn_inference.py --dataset mimic3 --grid 12x10 --preset standard --split all --workers 8
python 12_hybrid_cnn_inference.py --dataset mimic3 --grid 12x10 --preset standard --tfhe-decision --split all --workers 8
python 12_hybrid_cnn_inference.py --dataset mimic3 --grid 12x5  --preset precise  --split all --workers 8
python 12_hybrid_cnn_inference.py --dataset mimic3 --grid 12x5  --preset standard --split all --workers 8
python 12_hybrid_cnn_inference.py --dataset mimic3 --grid 12x5  --preset standard --tfhe-decision --split all --workers 8

echo ============================================================
echo  BLOCK 2: TABULAR - Hybrid LR (MIMIC-4 + MIMIC-3, 12x10 + 12x5)
echo ============================================================

python 12b_hybrid_tabular_lr.py --dataset mimic4 --grid 12x10 --preset precise  --split all --workers 8
python 12b_hybrid_tabular_lr.py --dataset mimic4 --grid 12x10 --preset standard --split all --workers 8
python 12b_hybrid_tabular_lr.py --dataset mimic4 --grid 12x10 --preset standard --tfhe-decision --split all --workers 8
python 12b_hybrid_tabular_lr.py --dataset mimic4 --grid 12x5  --preset precise  --split all --workers 8
python 12b_hybrid_tabular_lr.py --dataset mimic4 --grid 12x5  --preset standard --split all --workers 8
python 12b_hybrid_tabular_lr.py --dataset mimic4 --grid 12x5  --preset standard --tfhe-decision --split all --workers 8
python 12b_hybrid_tabular_lr.py --dataset mimic3 --grid 12x10 --preset precise  --split all --workers 8
python 12b_hybrid_tabular_lr.py --dataset mimic3 --grid 12x10 --preset standard --split all --workers 8
python 12b_hybrid_tabular_lr.py --dataset mimic3 --grid 12x10 --preset standard --tfhe-decision --split all --workers 8
python 12b_hybrid_tabular_lr.py --dataset mimic3 --grid 12x5  --preset precise  --split all --workers 8
python 12b_hybrid_tabular_lr.py --dataset mimic3 --grid 12x5  --preset standard --split all --workers 8
python 12b_hybrid_tabular_lr.py --dataset mimic3 --grid 12x5  --preset standard --tfhe-decision --split all --workers 8

python 13_make_summary.py

echo ============================================================
echo  BLOCK 3: IMAGE - Full Hybrid pipeline
echo ============================================================
cd /d C:\minor_project\hybrid-inteference\image_malaria

python 12_hybrid_inference.py --model cnn --preset precise  --split all --workers 8
python 12_hybrid_inference.py --model cnn --preset standard --split all --workers 8
python 12_hybrid_inference.py --model lr --preset precise  --split all --workers 8
python 12_hybrid_inference.py --model lr --preset standard --split all --workers 8
python 12_hybrid_inference.py --model lr --tfhe-sigmoid --preset standard --split all --workers 8
python 12_hybrid_inference.py --model lr --tfhe-sigmoid --preset precise  --split all --workers 8

python 15_hybrid_batch.py --model cnn --preset standard --split all --workers 2
python 15_hybrid_batch.py --model cnn --preset precise  --split all --workers 2
python 15_hybrid_batch.py --model lr --preset standard --split all --workers 2
python 15_hybrid_batch.py --model lr --preset precise  --split all --workers 2
python 15_hybrid_batch.py --model lr --tfhe-sigmoid --preset standard --split all --workers 2
python 15_hybrid_batch.py --model cnn --preset standard --decision --split all --workers 2

python 14_hybrid_threshold.py --model cnn --preset standard --split test --workers 8
python 14_hybrid_threshold.py --model lr  --preset standard --split test --workers 8

python 13_make_summary.py

echo.
echo ============================================================
echo  ALL HYBRID RUNS DONE
echo ============================================================
pause
