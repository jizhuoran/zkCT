import copy

import numpy as np
import pytest

from zktee.client import LocalAuditClient, public_statement, verify_production
from zktee.common import ProductionUnavailable, ValidationError, array_digest
from zktee.executor import DevelopmentExecutor
from zktee.protocol import executor_digest, new_key, nonce, public_key_hex, sign


@pytest.fixture
def session(bundle, policy):
    path, meta = bundle
    key = new_key()
    endpoint = DevelopmentExecutor(path, meta["commitment"], key)
    client = LocalAuditClient(path, meta["commitment"], policy, endpoint.public_key, executor_digest())
    challenge = nonce()
    evidence = endpoint.open_session(challenge)
    client.accept_session(evidence, challenge)
    tokens = np.arange(8, dtype=np.int64)
    request_challenge = nonce()
    output, receipt = endpoint.infer(tokens, request_challenge)
    return endpoint, client, key, tokens, output, receipt, request_challenge


def test_happy_path_and_receipt_replay(session):
    _, client, _, tokens, output, receipt, challenge = session
    result = client.verify_response(tokens, output, receipt, challenge)
    assert result["status"] == "local-bindings-checked"
    assert not result["zero_knowledge"] and not result["hardware_attested"] and not result["execution_correctness_proven"]
    with pytest.raises(ValidationError, match="replay"):
        client.verify_response(tokens, output, receipt, challenge)


@pytest.mark.parametrize("field,value", [("commitment", "0" * 64), ("executor_digest", "0" * 64),
                                        ("session_id", "0" * 64), ("request_challenge", "0" * 64),
                                        ("evidence", "nvidia-attestation")])
def test_even_valid_signatures_require_correct_bindings(session, field, value):
    _, client, key, tokens, output, receipt, challenge = session
    payload = copy.deepcopy(receipt["payload"])
    payload[field] = value
    with pytest.raises(ValidationError):
        client.verify_response(tokens, output, sign(key, payload), challenge)


def test_wrong_signer_and_modified_output(session):
    _, client, _, tokens, output, receipt, challenge = session
    with pytest.raises(ValidationError, match="signature"):
        client.verify_response(tokens, output, sign(new_key(), receipt["payload"]), challenge)
    wrong = output.copy()
    wrong.flat[0] += 1
    with pytest.raises(ValidationError, match="output digest"):
        client.verify_response(tokens, wrong, receipt, challenge)
    wrong_input = tokens.copy()
    wrong_input[0] += 1
    with pytest.raises(ValidationError, match="input digest"):
        client.verify_response(wrong_input, output, receipt, challenge)


def test_signature_alone_cannot_prevent_malicious_signer_fabricating_output(session):
    _, client, key, tokens, output, receipt, challenge = session
    wrong = np.zeros_like(output)
    payload = copy.deepcopy(receipt["payload"])
    payload["output_digest"] = array_digest(wrong)
    # Explicit limitation test: possession of the dev key is sufficient to lie about execution.
    result = client.verify_response(tokens, wrong, sign(key, payload), challenge)
    assert not result["execution_correctness_proven"]


def test_session_challenge_and_signer_are_pinned(bundle, policy):
    path, meta = bundle
    endpoint = DevelopmentExecutor(path, meta["commitment"])
    client = LocalAuditClient(path, meta["commitment"], policy, endpoint.public_key, executor_digest())
    evidence = endpoint.open_session(nonce())
    with pytest.raises(ValidationError, match="challenge mismatch"):
        client.accept_session(evidence, nonce())
    forged_client = LocalAuditClient(path, meta["commitment"], policy, public_key_hex(new_key()), executor_digest())
    with pytest.raises(ValidationError, match="signature"):
        forged_client.accept_session(evidence, evidence["payload"]["client_challenge"])


def test_statement_cannot_weaken_pinned_policy(bundle, policy):
    path, meta = bundle
    endpoint = DevelopmentExecutor(path, meta["commitment"])
    c = LocalAuditClient(path, meta["commitment"], policy, endpoint.public_key, executor_digest())
    statement = public_statement(meta["commitment"], policy)
    c.check_statement(statement, policy)
    weaker = copy.deepcopy(policy)
    weaker["min_logical_macs"] = 0
    with pytest.raises(ValidationError):
        c.check_statement(public_statement(meta["commitment"], weaker), weaker)


def test_server_rejects_repeated_request_challenge(session):
    endpoint, _, _, tokens, _, _, challenge = session
    with pytest.raises(ValidationError, match="already used"):
        endpoint.infer(tokens, challenge)


def test_production_mode_never_accepts_development_evidence(session, policy):
    endpoint, _, _, _, _, receipt, _ = session
    with pytest.raises(ProductionUnavailable):
        verify_production(public_statement(endpoint.commitment, policy), receipt)
