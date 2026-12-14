"""
Common Hybrid (CKKS + TFHE/LWE) utilities shared across tabular and image pipelines.
"""
from .hybrid_context import PRESETS, make_ckks_context, get_preset_slots, get_preset_levels
from .hybrid_inference import (
    calibrate_im2col,
    im2col_cnn_init,
    im2col_cnn_forward,
    ckks_lr_forward,
    fold_threshold,
    load_eval_data,
)
from .tfhe_bridge import (
    make_lwe_key,
    ckks_to_lwe,
    ckks_batch_to_lwe_list,
    tfhe_pbs_sign,
    tfhe_pbs_sigmoid,
    lwe_decrypt_float,
)
from .metrics import evaluate_classification_fidelity, compute_split_metrics
from .utils import next_pow2, set_seed

make_ctx = make_ckks_context
levels = get_preset_levels
cnn_forward = im2col_cnn_forward
lr_forward = ckks_lr_forward
fold = fold_threshold


def cnn_init(ctx, W, fc=None, bias=None, img_h=28, img_w=28, kernel_h=7, kernel_w=7, stride=3, n_windows=64):
    fc_weights = fc if fc is not None else W.get("fc_w", W.get("fc"))
    final_bias = W.get("bias") if bias is None else bias
    return im2col_cnn_init(
        ctx, conv_w=W.get("conv_w", W.get("ker")), conv_b=W["conv_b"],
        fc_w=fc_weights, bias=final_bias, img_h=img_h, img_w=img_w,
        kernel_h=kernel_h, kernel_w=kernel_w, stride=stride, n_windows=n_windows
    )


def load_eval(model, split="all", n=0, scale_pct=100.0, models_dir=None, tag=None):
    if models_dir is None or tag is None:
        import config as C
        models_dir = models_dir or getattr(C, "MODELS", None)
        tag = tag or getattr(C, "TAG", None)
    return load_eval_data(models_dir, tag, model, split=split, n=n, scale_pct=scale_pct)
