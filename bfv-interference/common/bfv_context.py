"""
BFV scheme context and preset parameters for TenSEAL / Microsoft SEAL.
Uses batching-compatible primes (t = 1 mod 2N) so N full integer slots are available.
"""
import tenseal as ts

PRESETS = {
    # standard: N=8192, 30-bit plain_modulus (~5.3e8 signed range), 8192 SIMD slots
    "standard": {
        "poly": 8192,
        "plain_modulus": 1073872897,
        "scale_x": 32,
        "scale_w": 32,
        "depth": 3,
        "description": "N=8192, 30-bit plain_modulus; fast quantized inference (scale 32)"
    },
    # precise: N=16384, 40-bit plain_modulus (~5.5e11 signed range), 16384 SIMD slots
    "precise": {
        "poly": 16384,
        "plain_modulus": 1099511922689,
        "scale_x": 128,
        "scale_w": 128,
        "depth": 4,
        "description": "N=16384, 40-bit plain_modulus; high-precision quantized inference (scale 128)"
    },
    # deep: N=32768, 50-bit plain_modulus (~5.6e14 signed range), 32768 SIMD slots
    "deep": {
        "poly": 32768,
        "plain_modulus": 1125899908022273,
        "scale_x": 32,
        "scale_w": 32,
        "depth": 7,
        "sign_iters": 1,
        "description": "N=32768, 50-bit plain_modulus; supports deeper polynomial evaluation"
    }
}


def make_bfv_context(preset="precise", galois=True):
    """Constructs a TenSEAL BFV scheme context using the configured preset."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from: {list(PRESETS.keys())}")
    p = PRESETS[preset]
    ctx = ts.context(
        ts.SCHEME_TYPE.BFV,
        poly_modulus_degree=p["poly"],
        plain_modulus=p["plain_modulus"],
    )
    if galois:
        ctx.generate_galois_keys()
    return ctx


def get_preset_slots(preset):
    """Returns number of SIMD integer slots available for a preset (full poly_modulus_degree N)."""
    return PRESETS[preset]["poly"]


def get_preset_scales(preset):
    """Returns (scale_x, scale_w) integer quantization factors for a preset."""
    p = PRESETS[preset]
    return p["scale_x"], p["scale_w"]
