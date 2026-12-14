@echo off
REM ============================================================
REM  FULL BFV PIPELINE - Matches all 32 runs of ckks-private-inference
REM  Run from: C:\minor_project\bfv-interference
REM ============================================================

echo ============================================================
echo  BLOCK 1: TABULAR - BFV CNN (MIMIC-4 + MIMIC-3, 12x10 + 12x5)
echo ============================================================
cd /d C:\minor_project\bfv-interference\tabular_mimic

python 12_bfv_cnn_inference.py --dataset mimic4 --grid 12x10 --preset precise  --split all --workers 8
python 12_bfv_cnn_inference.py --dataset mimic4 --grid 12x10 --preset standard --split all --workers 8
python 12_bfv_cnn_inference.py --dataset mimic4 --grid 12x5  --preset precise  --split all --workers 8
python 12_bfv_cnn_inference.py --dataset mimic4 --grid 12x5  --preset standard --split all --workers 8
python 12_bfv_cnn_inference.py --dataset mimic3 --grid 12x10 --preset precise  --split all --workers 8
python 12_bfv_cnn_inference.py --dataset mimic3 --grid 12x10 --preset standard --split all --workers 8
python 12_bfv_cnn_inference.py --dataset mimic3 --grid 12x5  --preset precise  --split all --workers 8
python 12_bfv_cnn_inference.py --dataset mimic3 --grid 12x5  --preset standard --split all --workers 8

echo ============================================================
echo  BLOCK 2: TABULAR - BFV LR (MIMIC-4 + MIMIC-3, 12x10 + 12x5)
echo ============================================================

python 12b_bfv_tabular_lr.py --dataset mimic4 --grid 12x10 --preset precise  --split all --workers 8
python 12b_bfv_tabular_lr.py --dataset mimic4 --grid 12x10 --preset standard --split all --workers 8
python 12b_bfv_tabular_lr.py --dataset mimic4 --grid 12x5  --preset precise  --split all --workers 8
python 12b_bfv_tabular_lr.py --dataset mimic4 --grid 12x5  --preset standard --split all --workers 8
python 12b_bfv_tabular_lr.py --dataset mimic3 --grid 12x10 --preset precise  --split all --workers 8
python 12b_bfv_tabular_lr.py --dataset mimic3 --grid 12x10 --preset standard --split all --workers 8
python 12b_bfv_tabular_lr.py --dataset mimic3 --grid 12x5  --preset precise  --split all --workers 8
python 12b_bfv_tabular_lr.py --dataset mimic3 --grid 12x5  --preset standard --split all --workers 8

python 13_make_summary.py

echo ============================================================
echo  BLOCK 3: IMAGE - Full BFV pipeline (16 runs matching CKKS)
echo ============================================================
cd /d C:\minor_project\bfv-interference\image_malaria

python 12_bfv_inference.py --model cnn --preset precise  --split all --workers 8
python 12_bfv_inference.py --model cnn --preset standard --split all --workers 8
python 12_bfv_inference.py --model lr --poly 0 --preset precise  --split all --workers 8
python 12_bfv_inference.py --model lr --poly 0 --preset standard --split all --workers 8
python 12_bfv_inference.py --model lr --poly 3 --preset precise  --split all --workers 8
python 12_bfv_inference.py --model lr --poly 5 --preset deep     --split all --workers 8

python 15_bfv_batch.py --model cnn --preset standard --split all --workers 2
python 15_bfv_batch.py --model cnn --preset deep     --split all --workers 2
python 15_bfv_batch.py --model lr --poly 0 --preset standard --split all --workers 2
python 15_bfv_batch.py --model lr --poly 0 --preset precise  --split all --workers 2
python 15_bfv_batch.py --model lr --poly 3 --preset precise  --split all --workers 2
python 15_bfv_batch.py --model cnn --preset deep --decision --iters 1 --split all --workers 2
python 15_bfv_batch.py --model cnn --preset deep --decision --iters 1 --scale-pct 99 --split all --workers 2
python 15_bfv_batch.py --model cnn --preset deep --decision --iters 1 --scale-pct 95 --split all --workers 2

python 14_bfv_threshold.py --model cnn --preset deep --iters 1 --split test --workers 8
python 14_bfv_threshold.py --model lr  --preset deep --iters 1 --split test --workers 8

python 13_make_summary.py

echo.
echo ============================================================
echo  ALL BFV RUNS DONE
echo ============================================================
pause
