"""
Common BFV and evaluation utilities shared across tabular and image pipelines.
"""
from .bfv_context import PRESETS, make_bfv_context, get_preset_slots, get_preset_scales
from .bfv_inference import (
    quantize_array,
    quantize_scalar,
    bfv_lr_forward,
    bfv_cnn_init,
    bfv_cnn_forward,
    fit_sigmoid_poly,
    poly_sigmoid_plain,
    poly_sigmoid_bfv,
    sign_poly_plain,
    sign_poly_bfv,
    saturation_input,
    fold_threshold,
    load_eval_data,
)
from .metrics import evaluate_classification_fidelity, compute_split_metrics
from .utils import run_chunked_inference, next_pow2, set_seed

make_ctx = make_bfv_context
fold = fold_threshold


def cnn_init(W, fc=None, bias=None, img_h=28, img_w=28, kernel_h=7, kernel_w=7, stride=3,
             scale_x=64, scale_w=64, static_w=None):
    return bfv_cnn_init(
        W, fc=fc, bias=bias, img_h=img_h, img_w=img_w,
        kernel_h=kernel_h, kernel_w=kernel_w, stride=stride,
        scale_x=scale_x, scale_w=scale_w, static_w=static_w
    )


def load_eval(model, split="all", n=0, scale_pct=100.0, models_dir=None, tag=None):
    if models_dir is None or tag is None:
        import config as C
        models_dir = models_dir or getattr(C, "MODELS", None)
        tag = tag or getattr(C, "TAG", None)
    return load_eval_data(models_dir, tag, model, split=split, n=n, scale_pct=scale_pct)
