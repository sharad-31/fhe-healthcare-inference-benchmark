"""
config.py - Hybrid (CKKS + TFHE) MIMIC tabular pipeline settings.
Falls back to ckks-private-inference/tabular_mimic/models (read-only) if local models/ is empty.
"""
import os
import sys
from pathlib import Path

ROOT_REPO = Path(__file__).resolve().parent.parent
if str(ROOT_REPO) not in sys.path:
    sys.path.insert(0, str(ROOT_REPO))

from common.hybrid_context import PRESETS

DATASET  = os.environ.get("MIMIC_DATASET", "mimic4")
N_VITALS = int(os.environ.get("N_VITALS", 10))
assert DATASET in ("mimic3", "mimic4")

WINDOW_H  = 48
BIN_HOURS = 4
N_BINS    = WINDOW_H // BIN_HOURS
GRID      = (N_BINS, N_VITALS)
KERNEL_H  = 3
KERNEL_W  = N_VITALS
N_WINDOWS = N_BINS - KERNEL_H + 1
CHANNELS  = 4
TARGET    = "los7"
SEED      = 42

ROOT   = Path(__file__).resolve().parent
RAW    = ROOT / "data" / "raw" / DATASET
PROC   = ROOT / "data" / "processed"
_LOCAL_MODELS = ROOT / "models"
_CKKS_MODELS = ROOT_REPO.parent / "ckks-private-inference" / "tabular_mimic" / "models"
MODELS = _LOCAL_MODELS if (_LOCAL_MODELS.exists() and any(_LOCAL_MODELS.iterdir())) else (
    _CKKS_MODELS if _CKKS_MODELS.exists() else _LOCAL_MODELS
)
REPORT = ROOT / "reports"
TAG    = f"{DATASET}_{N_BINS}x{N_VITALS}_{TARGET}"

for p in (RAW, PROC, _LOCAL_MODELS, REPORT):
    p.mkdir(parents=True, exist_ok=True)
