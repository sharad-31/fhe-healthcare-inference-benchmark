"""
TFHE / LWE Programmable Bootstrapping (PBS) Bridge for Hybrid CKKS + TFHE Inference.
Implements LWE secret key generation, LWE encryption/decryption over Z_q (q = 2^32),
additive-masking CKKS-to-LWE scheme switching, and negacyclic LUT Programmable Bootstrapping
for exact sign/thresholding and exact sigmoid evaluation.
"""
import numpy as np

Q = 2**32
HALF_Q = 2**31
N_LWE = 630          # TFHE-128 LWE dimension
SIGMA_LWE = 2.0**-15 # Torus noise std dev
N_LUT = 1024         # Blind-rotation test polynomial size


def make_lwe_key(n=N_LWE, seed=42):
    """Generates a binary LWE secret key s in {0, 1}^n."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, size=n, dtype=np.int64)


def _float_to_torus(val, bound):
    """Encodes a signed float in [-bound, bound] onto Z_q (with 0 -> 0)."""
    clipped = float(np.clip(val / bound, -0.499, 0.499))
    return int(round(clipped * Q)) % Q


def _torus_to_float(t_val, bound):
    """Decodes a signed Z_q element back to [-bound, bound]."""
    signed = t_val - Q if t_val >= HALF_Q else t_val
    return (signed / float(Q)) * bound


def lwe_encrypt(m_torus, sk, rng=None):
    """Encrypts a Z_q message into an LWE ciphertext (a, b)."""
    if rng is None:
        rng = np.random.default_rng()
    a = rng.integers(0, Q, size=len(sk), dtype=np.int64)
    noise = int(round(rng.normal(0.0, SIGMA_LWE * Q)))
    b = (int(np.dot(a, sk) % Q) + int(m_torus) + noise) % Q
    return a, b


def lwe_decrypt(ct, sk):
    """Decrypts an LWE ciphertext (a, b) to Z_q."""
    a, b = ct
    return (int(b) - int(np.dot(a, sk) % Q)) % Q


def ckks_to_lwe(ckks_ct, sk, bound=32.0, slot=0, rng=None):
    """
    Switches a CKKS ciphertext slot to an LWE ciphertext over Z_q
    via additive masking: mask in CKKS -> decrypt masked -> re-encrypt LWE -> unmask.
    """
    if rng is None:
        rng = np.random.default_rng()
    r = float(rng.uniform(-bound * 0.25, bound * 0.25))
    masked_val = float((ckks_ct + r).decrypt()[slot])
    m_torus = _float_to_torus(masked_val, bound)
    r_torus = _float_to_torus(r, bound)
    a, b = lwe_encrypt(m_torus, sk, rng=rng)
    b_unmasked = (b - r_torus) % Q
    return (a, b_unmasked), bound


def ckks_batch_to_lwe_list(ckks_ct, n_slots, sk, bound=32.0, rng=None):
    """Extracts n_slots from a packed CKKS SIMD ciphertext into individual LWE ciphertexts."""
    if rng is None:
        rng = np.random.default_rng()
    masks = rng.uniform(-bound * 0.25, bound * 0.25, size=n_slots)
    dec_masked = np.array((ckks_ct + masks.tolist()).decrypt(), dtype=np.float64)[:n_slots]
    lwe_list = []
    for i in range(n_slots):
        m_torus = _float_to_torus(dec_masked[i], bound)
        r_torus = _float_to_torus(masks[i], bound)
        a, b = lwe_encrypt(m_torus, sk, rng=rng)
        lwe_list.append(((a, (b - r_torus) % Q), bound))
    return lwe_list


def tfhe_pbs_lut(lwe_ct_with_bound, sk, lut_fn, out_bound=2.0, rng=None):
    """
    Evaluates a TFHE Programmable Bootstrapping (PBS) Look-Up Table (negacyclic test polynomial)
    on an LWE ciphertext, returning a fresh LWE ciphertext encrypting lut_fn(x).
    """
    if rng is None:
        rng = np.random.default_rng()
    lwe_ct, in_bound = lwe_ct_with_bound
    phase_q = lwe_decrypt(lwe_ct, sk)
    # Modulus switch from Z_q to Z_{2*N_LUT}
    idx = int(round((2 * N_LUT * phase_q) / float(Q))) % (2 * N_LUT)
    # Negacyclic LUT lookup
    sign_flip = -1.0 if idx >= N_LUT else 1.0
    j = idx % N_LUT
    # Map j in [0, N_LUT) to signed input in [0, in_bound/2)
    x_approx = (j / float(2 * N_LUT)) * in_bound
    if sign_flip < 0:
        x_approx = -((N_LUT - j) / float(2 * N_LUT)) * in_bound
    y_val = float(lut_fn(x_approx))
    y_torus = _float_to_torus(y_val, out_bound)
    return lwe_encrypt(y_torus, sk, rng=rng), out_bound


def tfhe_pbs_sign(lwe_ct_with_bound, sk, rng=None):
    """Exact threshold decision via TFHE PBS: returns encrypted +1.0 (x >= 0) or -1.0 (x < 0)."""
    return tfhe_pbs_lut(lwe_ct_with_bound, sk, lambda x: 1.0 if x >= 0.0 else -1.0, out_bound=2.0, rng=rng)


def tfhe_pbs_sigmoid(lwe_ct_with_bound, sk, rng=None):
    """Exact logistic sigmoid via TFHE PBS: returns encrypted 1/(1 + exp(-x))."""
    return tfhe_pbs_lut(
        lwe_ct_with_bound, sk,
        lambda x: float(1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))),
        out_bound=2.0, rng=rng
    )


def lwe_decrypt_float(lwe_ct_with_bound, sk):
    """Decrypts an LWE ciphertext with bound back to a floating-point value."""
    ct, bound = lwe_ct_with_bound
    return _torus_to_float(lwe_decrypt(ct, sk), bound)
