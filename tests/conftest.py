from pathlib import Path

import pytest

from zktee.common import read_json
from zktee.package import build_package

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def source():
    return (ROOT / "examples" / "decoder.py").read_text()


@pytest.fixture
def spec():
    return read_json(ROOT / "examples" / "model_spec.json")


@pytest.fixture
def policy():
    return read_json(ROOT / "examples" / "policy.json")


@pytest.fixture
def bundle(tmp_path, source, spec):
    path = tmp_path / "private"
    meta = build_package(source, spec, path)
    return path, meta
