"""The branded CuPy import guard."""

from __future__ import annotations

import builtins
import importlib.util

import pytest

from pyramids_cuda._optional import CudaExtraNotInstalled, cuda_hint, import_cupy

_HAS_CUPY = importlib.util.find_spec("cupy") is not None


def test_cuda_hint_keeps_the_lead_and_names_both_extras():
    """The hint preserves the lead verbatim and names the two install extras."""
    hint = cuda_hint("The GPU path requires 'cupy'.")
    assert hint.startswith("The GPU path requires 'cupy'.")
    assert "pyramids-cuda[cuda12]" in hint
    assert "pyramids-cuda[cuda11]" in hint


def test_not_installed_error_is_a_modulenotfound_subclass():
    """So `pytest.importorskip` and `except ModuleNotFoundError` guards treat it as 'absent'."""
    assert issubclass(CudaExtraNotInstalled, ModuleNotFoundError)


@pytest.mark.skipif(
    _HAS_CUPY, reason="cupy is installed; the absent-path branch cannot be exercised"
)
def test_import_cupy_raises_branded_when_absent():
    """Without cupy, the guard raises the branded error naming the extras, not a bare ImportError."""
    with pytest.raises(CudaExtraNotInstalled) as excinfo:
        import_cupy()
    assert "cupy" in str(excinfo.value)
    assert "pyramids-cuda[cuda12]" in str(excinfo.value)


@pytest.mark.skipif(not _HAS_CUPY, reason="cupy not installed")
def test_import_cupy_returns_the_module_when_present():
    """With cupy installed, the guard returns the module itself."""
    module = import_cupy()
    assert module.__name__ == "cupy"


def test_import_cupy_can_be_monkeypatched_to_fail(monkeypatch):
    """Force the ImportError arm regardless of whether cupy is installed, to cover the branded raise.

    Removes `cupy` from the import system for the duration so `import cupy` inside the guard fails,
    proving the branded translation runs on every platform (CI has no cupy, but this keeps the
    coverage honest where a developer does).
    """
    real_import = builtins.__import__

    def _no_cupy(name, *args, **kwargs):
        if name == "cupy" or name.startswith("cupy."):
            raise ImportError("blocked for the test")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(__import__("sys").modules, "cupy", raising=False)
    monkeypatch.setattr(builtins, "__import__", _no_cupy)
    with pytest.raises(CudaExtraNotInstalled):
        import_cupy()
