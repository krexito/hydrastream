"""Smoke test verifying clean package layout."""
import hydrastream


def test_version() -> None:
    assert hydrastream.__version__ == "0.1.0"
