"""Local development endpoint. Signatures are not TEE attestation or execution proofs."""

import time

import numpy as np

from .common import array_digest
from .ir import require
from .package import load_package
from .protocol import DEVELOPMENT, check_nonce, executor_digest, new_key, nonce, public_key_hex, sign
from .runtime import execute


class DevelopmentExecutor:
    def __init__(self, package_path, expected_commitment, key=None):
        self._meta, self._weights = load_package(package_path, expected_commitment)
        self._key = key if key is not None else new_key()
        self.public_key = public_key_hex(self._key)
        self.commitment = self._meta["commitment"]
        self.measurement = executor_digest()
        self._session = None
        self._used = set()

    def open_session(self, challenge):
        check_nonce(challenge)
        self._session = nonce()
        return sign(self._key, {"schema": "zktee/session/v1", "evidence": DEVELOPMENT,
                               "commitment": self.commitment, "executor_digest": self.measurement,
                               "client_challenge": challenge, "session_id": self._session})

    def infer(self, tokens, challenge):
        require(self._session is not None, "open an authenticated development session first")
        check_nonce(challenge)
        require(challenge not in self._used, "request challenge already used")
        # Snapshot mutable caller input before hashing and execution.
        require(isinstance(tokens, np.ndarray), "tokens must be a NumPy array")
        request = tokens.copy()
        start = time.perf_counter_ns()
        output, accounting = execute(self._meta["manifest"], self._weights, request)
        elapsed = time.perf_counter_ns() - start
        self._used.add(challenge)
        receipt = sign(self._key, {"schema": "zktee/receipt/v1", "evidence": DEVELOPMENT,
                                  "commitment": self.commitment, "executor_digest": self.measurement,
                                  "session_id": self._session, "request_challenge": challenge,
                                  "input_digest": array_digest(request), "output_digest": array_digest(output),
                                  "elapsed_ns": elapsed, "accounting": accounting})
        return output, receipt
