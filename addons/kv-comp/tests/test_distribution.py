"""Tests for the installed standalone API and compiler cache."""
from importlib.metadata import version
from pathlib import Path

import pytest

import hydrastream_kv_comp as kv
from hydrastream_kv_comp.kernels import dynamic_kv_attn as kernel


def test_public_api() -> None:
    assert kv.__version__ == version("hydrastream-kv-comp")
    assert kv.HydraKVCompV2Cache.__module__.startswith("hydrastream_kv_comp.")
    assert all(hasattr(kv, name) for name in kv.__all__)


def test_compile_failure_leaves_no_partial_library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(source: Path, dest: Path) -> None:
        assert source.is_file()
        assert dest.is_relative_to(tmp_path.resolve())
        dest.write_bytes(b"partial")
        raise RuntimeError("test compiler failure")

    monkeypatch.setenv("HYDRASTREAM_KV_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(kernel.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(kernel.torch.cuda, "get_device_capability", lambda: (8, 0))
    monkeypatch.setattr(kernel, "_ensure_windows_msvc_on_path", lambda: None)
    monkeypatch.setattr(kernel, "_build_pure_cuda_dll", fail)
    with pytest.raises(RuntimeError, match="test compiler failure"):
        kernel.load_dynamic_kv_lib(force_rebuild=True)
    assert not list(tmp_path.rglob("*.dll"))
    assert not list(tmp_path.rglob("*.so"))
