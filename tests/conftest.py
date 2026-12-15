import pytest

torch = pytest.importorskip("torch", reason="PyTorch is required")


def cuda_available() -> bool:
    return torch.cuda.is_available()


requires_cuda = pytest.mark.skipif(not cuda_available(), reason="needs a CUDA GPU")
requires_ext = pytest.mark.skipif(
    not __import__("importlib").util.find_spec("ssa._C"),
    reason="ssa._C not built",
)
