"""Offline local audit and client binding. Production verification fails closed."""

import numpy as np

from .analysis import ANALYZER, check_policy
from .common import ProductionUnavailable, array_digest, canonical, digest
from .ir import require
from .package import load_package
from .protocol import DEVELOPMENT, check_nonce, verify_signature


def public_statement(commitment, policy):
    return {"schema": "zktee/static-statement/v1", "commitment": commitment,
            "analyzer": ANALYZER, "policy": policy,
            "proof": {"kind": "unavailable", "reason": "This local-audit artifact is not a ZK proof. Use zk-prove for a real static proof."}}


def verify_production(statement, attestation=None):
    # There is intentionally no fallback to signatures, booleans or local reports.
    raise ProductionUnavailable("Online execution verification requires validated CPU/GPU attestation, which is not implemented. Use zk-prove/zk-verify for static IR validity and cost proofs; those do not prove inference execution.")


class LocalAuditClient:
    """Requires the PRIVATE bundle, so this mode does not provide model privacy.

    commitment, policy and the signer key must be pinned by the client through a
    trusted channel. A key distributed by the untrusted endpoint is not a trust root.
    """

    def __init__(self, package_path, expected_commitment, policy, trusted_public_key, expected_executor_digest):
        meta, _ = load_package(package_path, expected_commitment)
        self.report = check_policy(meta["manifest"]["ir"], policy)
        self.commitment = expected_commitment
        self.policy_digest = digest("zktee/policy/v1", policy)
        self.trusted_public_key = trusted_public_key
        self.executor_digest = expected_executor_digest
        self._input_shape = meta["manifest"]["ir"]["input"]["shape"]
        types = {w["id"]: w["shape"] for w in meta["manifest"]["ir"]["weights"]}
        types.update({n["id"]: n["shape"] for n in meta["manifest"]["ir"]["instructions"]})
        self._output_shape = types[meta["manifest"]["ir"]["output"]]
        self.session = None
        self._session_challenges = set()
        self._request_challenges = set()

    def check_statement(self, statement, expected_policy):
        expected = public_statement(self.commitment, expected_policy)
        require(canonical(statement) == canonical(expected), "static statement does not match pinned policy/model")
        require(digest("zktee/policy/v1", expected_policy) == self.policy_digest, "policy changed after local audit")

    def accept_session(self, evidence, challenge):
        check_nonce(challenge)
        require(challenge not in self._session_challenges, "session challenge already accepted")
        p = verify_signature(evidence, self.trusted_public_key)
        require(set(p) == {"schema", "evidence", "commitment", "executor_digest", "client_challenge", "session_id"}, "invalid session fields")
        require(p["schema"] == "zktee/session/v1" and p["evidence"] == DEVELOPMENT, "unsupported session evidence")
        self._identity(p)
        require(p["client_challenge"] == challenge, "session challenge mismatch")
        check_nonce(p["session_id"])
        self.session = p["session_id"]
        self._session_challenges.add(challenge)

    def _identity(self, payload):
        require(payload["commitment"] == self.commitment, "model commitment mismatch")
        require(payload["executor_digest"] == self.executor_digest, "executor identity mismatch")

    def verify_response(self, tokens, output, receipt, challenge):
        require(self.session is not None, "client has no accepted session")
        check_nonce(challenge)
        require(challenge not in self._request_challenges, "response replay detected")
        p = verify_signature(receipt, self.trusted_public_key)
        require(set(p) == {"schema", "evidence", "commitment", "executor_digest", "session_id", "request_challenge",
                           "input_digest", "output_digest", "elapsed_ns", "accounting"}, "invalid receipt fields")
        require(p["schema"] == "zktee/receipt/v1" and p["evidence"] == DEVELOPMENT, "unsupported receipt evidence")
        self._identity(p)
        require(p["session_id"] == self.session and p["request_challenge"] == challenge, "request/session binding mismatch")
        require(isinstance(tokens, np.ndarray) and tokens.dtype == np.dtype("int64") and list(tokens.shape) == self._input_shape,
                "client input shape/dtype mismatch")
        require(isinstance(output, np.ndarray) and output.dtype == np.dtype("float32")
                and list(output.shape) == self._output_shape and np.isfinite(output).all(), "client output shape/dtype mismatch")
        require(p["input_digest"] == array_digest(tokens), "input digest mismatch")
        require(p["output_digest"] == array_digest(output), "output digest mismatch")
        self._request_challenges.add(challenge)
        return {"status": "local-bindings-checked", "assurance": DEVELOPMENT,
                "static_analysis": "recomputed with private model disclosed to verifier",
                "execution_correctness_proven": False, "hardware_attested": False,
                "zero_knowledge": False, "commitment": self.commitment,
                "policy_digest": self.policy_digest}
