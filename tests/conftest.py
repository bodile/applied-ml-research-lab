from pathlib import Path

import pytest

from applied_ml_lab.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def smoke():
    return load_config(ROOT / "configs" / "smoke.yaml")
