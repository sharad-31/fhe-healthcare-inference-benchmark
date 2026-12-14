"""
Unified OpenFHE parameter presets and 128-bit HE security standard verification
for CKKS, Tuned BFV (A3), BGV with modulus switching (C1), and Hybrid CKKS-to-FHEW (A1).
"""
import math
import time
import openfhe as fhe

# Homomorphic Encryption Security Standard (Albrecht et al. 2018) 128-bit classic bounds
HE_STD_128_MAX_LOGQ = {
    1024: 27,
    2048: 54,
    4096: 109,
    8192: 218,
    16384: 438,
    32768: 881,
}

CKKS_PRESETS = {
    "standard": {"depth": 3, "scale_bits": 30, "first_mod": 50},
    "precise":  {"depth": 4, "scale_bits": 40, "first_mod": 60},
    "deep":     {"depth": 7, "scale_bits": 40, "first_mod": 60},
}

# Tuned BFV presets (A3): t selected from training-data range analysis so |z_int| < t/2
# with 128-bit security verified against OpenFHE HEStd_128_classic.
# Note: 46-bit prime t = 35184372121601 fits within Q_bits=300 at N=16384 with exact noise budget.
BFV_PRESETS = {
    "standard_tuned": {"depth": 3, "t": 1073872897,     "scale_mod": 50, "sx": 32,  "sw": 32},   # 30-bit prime
    "precise_tuned":  {"depth": 3, "t": 35184372121601, "scale_mod": 60, "sx": 64,  "sw": 64},   # 46-bit prime
}

BGV_PRESETS = {
    "standard": {"depth": 3, "t": 65537,      "sx": 8,  "sw": 8},
    "precise":  {"depth": 3, "t": 1073872897, "sx": 32, "sw": 32},
}


def verify_128bit_security(cc):
    """Verifies (N, log2(Q)) against Albrecht et al. 128-bit classic LWE bounds."""
    N = int(cc.GetRingDimension())
    log2_q = float(math.log2(cc.GetModulus()))
    bound = HE_STD_128_MAX_LOGQ.get(N, None)
    ok = (bound is not None) and (log2_q <= bound)
    return {"N": N, "log2_Q": round(log2_q, 2), "max_log2_Q_128bit": bound, "is_128bit_secure": ok}


def make_ckks_context(preset="standard", batch_size=0, rot_indices=None):
    p_cfg = CKKS_PRESETS[preset]
    params = fhe.CCParamsCKKSRNS()
    params.SetMultiplicativeDepth(p_cfg["depth"])
    params.SetScalingModSize(p_cfg["scale_bits"])
    params.SetFirstModSize(p_cfg["first_mod"])
    if batch_size > 0:
        params.SetBatchSize(batch_size)
    params.SetSecurityLevel(fhe.SecurityLevel.HEStd_128_classic)

    t0 = time.perf_counter()
    cc = fhe.GenCryptoContext(params)
    cc.Enable(fhe.PKESchemeFeature.PKE)
    cc.Enable(fhe.PKESchemeFeature.KEYSWITCH)
    cc.Enable(fhe.PKESchemeFeature.LEVELEDSHE)
    kp = cc.KeyGen()
    cc.EvalMultKeyGen(kp.secretKey)
    if rot_indices:
        cc.EvalRotateKeyGen(kp.secretKey, list(rot_indices))
    t_keygen = time.perf_counter() - t0
    return cc, kp, t_keygen, verify_128bit_security(cc)


def make_bfv_context(preset="precise_tuned", rot_indices=None):
    p_cfg = BFV_PRESETS[preset]
    params = fhe.CCParamsBFVRNS()
    params.SetPlaintextModulus(p_cfg["t"])
    params.SetMultiplicativeDepth(p_cfg["depth"])
    params.SetScalingModSize(p_cfg["scale_mod"])
    params.SetSecurityLevel(fhe.SecurityLevel.HEStd_128_classic)

    t0 = time.perf_counter()
    cc = fhe.GenCryptoContext(params)
    cc.Enable(fhe.PKESchemeFeature.PKE)
    cc.Enable(fhe.PKESchemeFeature.KEYSWITCH)
    cc.Enable(fhe.PKESchemeFeature.LEVELEDSHE)
    kp = cc.KeyGen()
    cc.EvalMultKeyGen(kp.secretKey)
    if rot_indices:
        cc.EvalRotateKeyGen(kp.secretKey, list(rot_indices))
    t_keygen = time.perf_counter() - t0
    sec = verify_128bit_security(cc)
    sec["t"] = p_cfg["t"]
    sec["t_bits"] = p_cfg["t"].bit_length()
    return cc, kp, t_keygen, sec


def make_bgv_context(preset="precise", rot_indices=None):
    p_cfg = BGV_PRESETS[preset]
    params = fhe.CCParamsBGVRNS()
    params.SetPlaintextModulus(p_cfg["t"])
    params.SetMultiplicativeDepth(p_cfg["depth"])
    params.SetSecurityLevel(fhe.SecurityLevel.HEStd_128_classic)

    t0 = time.perf_counter()
    cc = fhe.GenCryptoContext(params)
    cc.Enable(fhe.PKESchemeFeature.PKE)
    cc.Enable(fhe.PKESchemeFeature.KEYSWITCH)
    cc.Enable(fhe.PKESchemeFeature.LEVELEDSHE)
    kp = cc.KeyGen()
    cc.EvalMultKeyGen(kp.secretKey)
    if rot_indices:
        cc.EvalRotateKeyGen(kp.secretKey, list(rot_indices))
    t_keygen = time.perf_counter() - t0
    sec = verify_128bit_security(cc)
    sec["t"] = p_cfg["t"]
    sec["t_bits"] = p_cfg["t"].bit_length()
    return cc, kp, t_keygen, sec


def make_hybrid_context(num_slots=8, logQ_fhew=25, rot_indices=None):
    """
    Genuine OpenFHE CKKS-to-FHEW scheme-switching context (A1).
    No secret-key decryption occurs during server-side switching or bootstrapping.
    """
    params = fhe.CCParamsCKKSRNS()
    params.SetMultiplicativeDepth(3)
    params.SetScalingModSize(40)
    params.SetFirstModSize(50)
    params.SetBatchSize(num_slots)
    params.SetSecurityLevel(fhe.SecurityLevel.HEStd_128_classic)

    t0 = time.perf_counter()
    cc = fhe.GenCryptoContext(params)
    cc.Enable(fhe.PKESchemeFeature.PKE)
    cc.Enable(fhe.PKESchemeFeature.KEYSWITCH)
    cc.Enable(fhe.PKESchemeFeature.LEVELEDSHE)
    cc.Enable(fhe.PKESchemeFeature.ADVANCEDSHE)
    cc.Enable(fhe.PKESchemeFeature.SCHEMESWITCH)

    kp = cc.KeyGen()
    cc.EvalMultKeyGen(kp.secretKey)
    if rot_indices:
        cc.EvalRotateKeyGen(kp.secretKey, list(rot_indices))

    sw_params = fhe.SchSwchParams()
    sw_params.SetSecurityLevelCKKS(fhe.SecurityLevel.HEStd_128_classic)
    sw_params.SetSecurityLevelFHEW(fhe.BINFHE_PARAMSET.STD128)
    sw_params.SetCtxtModSizeFHEWLargePrec(logQ_fhew)
    sw_params.SetNumSlotsCKKS(num_slots)
    sw_params.SetNumValues(num_slots)
    sw_params.SetArbitraryFunctionEvaluation(True)

    lwesk = cc.EvalCKKStoFHEWSetup(sw_params)
    cc.EvalCKKStoFHEWKeyGen(kp, lwesk)
    cc.EvalCKKStoFHEWPrecompute(1.0)
    cc_bin = cc.GetBinCCForSchemeSwitch()
    t_keygen = time.perf_counter() - t0

    sec = verify_128bit_security(cc)
    sec["N_LWE"] = int(cc_bin.Getn())
    sec["q_LWE"] = int(cc_bin.Getq())
    return cc, kp, lwesk, cc_bin, t_keygen, sec
