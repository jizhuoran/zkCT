"""Development signatures and explicit, domain-separated protocol messages."""

import hashlib
import platform
import secrets
from pathlib import Path

import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from .common import ValidationError, canonical, digest
from .ir import ABI, require

DEVELOPMENT = "development-signature-no-hardware-attestation"


def nonce():
    return secrets.token_hex(32)


def check_nonce(value):
    require(isinstance(value, str) and len(value) == 64, "challenge must be 32 random bytes in hex")
    try:
        require(len(bytes.fromhex(value)) == 32, "invalid challenge")
    except ValueError as exc:
        raise ValidationError("invalid challenge") from exc


def public_key_hex(key):
    return key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()


def save_key(key, path):
    encoded = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    # Refuse to overwrite a key and create with restrictive permissions from the outset.
    import os
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(encoded)


def sign(key, payload):
    message = b"zktee/development-envelope/v1\x00" + canonical(payload)
    return {"payload": payload, "signature": key.sign(message).hex()}


def verify_signature(envelope, trusted_public_key):
    require(isinstance(envelope, dict) and set(envelope) == {"payload", "signature"}, "invalid signed envelope")
    try:
        key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(trusted_public_key))
        key.verify(bytes.fromhex(envelope["signature"]),
                   b"zktee/development-envelope/v1\x00" + canonical(envelope["payload"]))
    except (InvalidSignature, ValueError, TypeError) as exc:
        raise ValidationError("invalid development signature") from exc
    return envelope["payload"]


def executor_digest():
    """A reproducible local identity label, NOT a measurement authenticated by hardware."""
    root = Path(__file__).parent
    files = ("common.py", "ir.py", "package.py", "runtime.py", "protocol.py", "executor.py")
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files}
    return digest("zktee/development-executor/v1", {
        "files": hashes, "abi": ABI, "numpy": np.__version__, "python": platform.python_version()})


def new_key():
    return Ed25519PrivateKey.generate()
