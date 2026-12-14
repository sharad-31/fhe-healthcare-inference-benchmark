"""
A7: Real Client/Server Separation & Key/Memory/Communication Profiling.
- Client holds secretKey (and lwesk for Hybrid), encrypts inputs, and decrypts outputs.
- Server receives ONLY serialized public CryptoContext, PublicKey, EvalMultKey,
  and (if applicable) EvalAutomorphismKey / FHEW bootstrapping & switching keys.
"""
import os
import tempfile
from pathlib import Path
import psutil
import openfhe as fhe


def get_rss_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def _ser_bytes(obj, tmp_dir=None, tag="tmp"):
    try:
        return len(fhe.Serialize(obj, fhe.BINARY))
    except TypeError:
        p = Path(tmp_dir) / f"{tag}.bin"
        fhe.SerializeToFile(str(p), obj, fhe.BINARY)
        return p.stat().st_size


def profile_scheme_keys(scheme_name, cc, kp, lwesk=None, cc_bin=None, has_rot=False):
    """
    Serializes client-only secret keys and server-side public/eval/switch/boot keys
    to measure exact byte sizes without exposing secret keys to the server.
    """
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        sk_bytes = _ser_bytes(kp.secretKey)
        pk_bytes = _ser_bytes(kp.publicKey)
        cc_bytes = _ser_bytes(cc)

        mult_path = str(d / "eval_mult.bin")
        cc.SerializeEvalMultKey(mult_path, fhe.BINARY)
        eval_mult_bytes = Path(mult_path).stat().st_size

        rot_bytes = 0
        if has_rot:
            rot_path = str(d / "eval_rot.bin")
            cc.SerializeEvalAutomorphismKey(rot_path, fhe.BINARY)
            rot_bytes = Path(rot_path).stat().st_size

        lwe_sk_bytes = 0
        fhew_boot_bytes = 0
        fhew_switch_bytes = 0
        if lwesk is not None and cc_bin is not None:
            lwe_sk_bytes = _ser_bytes(lwesk, d, "lwesk")
            bt_key = cc_bin.GetBTKey()
            if bt_key is not None:
                fhew_boot_bytes = _ser_bytes(bt_key, d, "bt_key")
            elif hasattr(cc_bin, "GetBTKeyMap"):
                bt_map = cc_bin.GetBTKeyMap()
                if bt_map:
                    for k_id in bt_map:
                        key_obj = bt_map[k_id]
                        if hasattr(key_obj, "BSkey") and key_obj.BSkey is not None:
                            fhew_boot_bytes += _ser_bytes(key_obj.BSkey, d, f"bs_{k_id}")
                        if hasattr(key_obj, "KSkey") and key_obj.KSkey is not None:
                            fhew_switch_bytes += _ser_bytes(key_obj.KSkey, d, f"ks_{k_id}")
            sw_key = cc_bin.GetSwitchKey()
            if sw_key is not None and fhew_switch_bytes == 0:
                fhew_switch_bytes = _ser_bytes(sw_key, d, "sw_key")

    return {
        "scheme": scheme_name,
        "client_sk_MB": round((sk_bytes + lwe_sk_bytes) / (1024 ** 2), 4),
        "pk_MB": round(pk_bytes / (1024 ** 2), 4),
        "cryptocontext_MB": round(cc_bytes / (1024 ** 2), 4),
        "eval_mult_key_MB": round(eval_mult_bytes / (1024 ** 2), 4),
        "rot_key_MB": round(rot_bytes / (1024 ** 2), 4),
        "fhew_boot_key_MB": round(fhew_boot_bytes / (1024 ** 2), 4),
        "fhew_switch_key_MB": round(fhew_switch_bytes / (1024 ** 2), 4),
    }


class ServerEvaluator:
    """
    Strict server-side evaluator: instantiated ONLY from serialized public context
    and evaluation keys (zero secret key access).
    """
    def __init__(self, cc, pk, cc_bin=None):
        self.cc = cc
        self.pk = pk
        self.cc_bin = cc_bin
        assert not hasattr(self, "sk"), "Server must never hold a secret key!"

    @classmethod
    def from_serialized_bundle(cls, cc_bytes, pk_bytes, mult_key_path, rot_key_path=None):
        cc = fhe.DeserializeCryptoContextString(cc_bytes, fhe.BINARY)
        pk = fhe.DeserializePublicKeyString(pk_bytes, fhe.BINARY)
        cc.DeserializeEvalMultKey(mult_key_path, fhe.BINARY)
        if rot_key_path and Path(rot_key_path).exists():
            cc.DeserializeEvalAutomorphismKey(rot_key_path, fhe.BINARY)
        return cls(cc, pk)
