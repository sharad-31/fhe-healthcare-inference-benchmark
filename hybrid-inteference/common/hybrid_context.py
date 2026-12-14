"""
CKKS context presets for Hybrid (CKKS + TFHE/LWE) inference.
Because TFHE handles non-linearities (sigmoid, sign/thresholding), CKKS only needs
standard/precise depth (depth 3-4) even when evaluating encrypted decisions!
"""
import tenseal as ts

PRESETS = {
    "standard": {
        "poly": 8192,
        "coeff": [50, 30, 30, 30, 50],
        "scale": 2**30,
        "depth": 3,
        "description": "N=8192, scale 2^30; CKKS linear/conv + TFHE PBS non-linearity"
    },
    "precise": {
        "poly": 16384,
        "coeff": [60, 40, 40, 40, 40, 60],
        "scale": 2**40,
        "depth": 4,
        "description": "N=16384, scale 2^40; high-precision CKKS linear/conv + TFHE PBS non-linearity"
    }
}


def make_ckks_context(preset="standard", galois=True):
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from: {list(PRESETS.keys())}")
    p = PRESETS[preset]
    ctx = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=p["poly"],
        coeff_mod_bit_sizes=p["coeff"],
    )
    ctx.global_scale = p["scale"]
    if galois:
        ctx.generate_galois_keys()
    return ctx


def get_preset_slots(preset):
    return PRESETS[preset]["poly"] // 2


def get_preset_levels(preset):
    return len(PRESETS[preset]["coeff"]) - 2
