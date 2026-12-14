"""
config.py - BFV image pipeline settings (NIH Malaria cell images).
Automatically falls back to ckks-private-inference/image_malaria/models (read-only)
if local models/ is empty.
"""
import os
import sys
from pathlib import Path

ROOT_REPO = Path(__file__).resolve().parent.parent
if str(ROOT_REPO) not in sys.path:
    sys.path.insert(0, str(ROOT_REPO))

from common.bfv_context import PRESETS
from common.utils import next_pow2

DATASET  = os.environ.get("IMG_DATASET", "malaria")
IMG      = int(os.environ.get("IMG", 28))
KERNEL   = int(os.environ.get("KERNEL", 7))
STRIDE   = int(os.environ.get("STRIDE", 3))
CHANNELS = int(os.environ.get("CHANNELS", 4))
assert (IMG - KERNEL) % STRIDE == 0, "(IMG - KERNEL) must be divisible by STRIDE"
SIDE      = (IMG - KERNEL) // STRIDE + 1
N_WINDOWS = SIDE * SIDE

CLASSES = {"Uninfected": 0, "Parasitized": 1}
SEED = 42

ROOT   = Path(__file__).resolve().parent
RAW    = ROOT / "data" / "raw" / DATASET
PROC   = ROOT / "data" / "processed"
_LOCAL_MODELS = ROOT / "models"
_CKKS_MODELS = ROOT_REPO.parent / "ckks-private-inference" / "image_malaria" / "models"
MODELS = _LOCAL_MODELS if (_LOCAL_MODELS.exists() and any(_LOCAL_MODELS.iterdir())) else (
    _CKKS_MODELS if _CKKS_MODELS.exists() else _LOCAL_MODELS
)
REPORT = ROOT / "reports"
TAG    = f"{DATASET}_{IMG}" + ("" if (CHANNELS, KERNEL, STRIDE) == (4, 7, 3) else f"_c{CHANNELS}k{KERNEL}s{STRIDE}")

for p in (RAW, PROC, _LOCAL_MODELS, REPORT):
    p.mkdir(parents=True, exist_ok=True)
