"""Canonical encodings and domain-separated hashes shared across the protocol."""

import hashlib
import json
from pathlib import Path

import numpy as np


class ValidationError(ValueError):
    pass


class ProductionUnavailable(ValidationError):
    pass


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")


def digest(domain, value):
    return hashlib.sha256(domain.encode() + b"\x00" + canonical(value)).hexdigest()


def array_digest(array):
    a = np.asarray(array)
    if a.dtype.kind not in "fi" or a.dtype.itemsize not in (4, 8):
        raise ValidationError("unsupported array dtype")
    a = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))
    header = canonical({"shape": list(a.shape), "dtype": a.dtype.str})
    return hashlib.sha256(b"zktee/tensor/v1\x00" + header + b"\x00" + a.tobytes()).hexdigest()


def write_json(path, value):
    Path(path).write_bytes(canonical(value) + b"\n")


def read_json(path):
    return parse_json(Path(path).read_bytes())


def parse_json(encoded):
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValidationError(f"duplicate JSON key: {key}")
            result[key] = value
        return result
    return json.loads(encoded, object_pairs_hook=unique_keys,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValidationError(x)))
