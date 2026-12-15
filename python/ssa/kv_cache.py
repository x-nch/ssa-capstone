"""Block-major KV cache: [n_blocks, B, H_kv, d] for coalesced gathers."""

from __future__ import annotations


class BlockMajorKVCache:
    """Contiguous per-block storage so a selected block is one DMA region."""

    def __init__(self, n_blocks: int, block_size: int, n_kv_heads: int,
                 head_dim: int, dtype: str = "float16"):
        self.n_blocks = n_blocks
        self.block_size = block_size
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        # TODO(M1): allocate the underlying tensors when torch is available.

    def block_offset(self, block_id: int) -> int:
        """Element offset of a block (used by the offload path)."""
        return block_id * self.block_size * self.n_kv_heads * self.head_dim
