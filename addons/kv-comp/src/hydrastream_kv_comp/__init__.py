"""Public interface for the standalone HydraStream KV cache."""
from importlib.metadata import version

from .kv_compress_v2 import (
    HydraFullGraphDecoder,
    HydraKVCompV2Cache,
    HydraKVCompV2Config,
    create_hybrid_kv_comp_v2_cache,
    hydra_hybrid_kv_comp_v2,
    hydra_kv_comp_v2,
    patch_hybrid_kv_comp_v2,
    patch_model_kv_comp_v2,
    prefill_chunked,
    unpatch_hybrid_kv_comp_v2,
    unpatch_model_kv_comp_v2,
)

__version__ = version("hydrastream-kv-comp")
__all__ = [
    "HydraFullGraphDecoder",
    "HydraKVCompV2Cache",
    "HydraKVCompV2Config",
    "create_hybrid_kv_comp_v2_cache",
    "hydra_hybrid_kv_comp_v2",
    "hydra_kv_comp_v2",
    "patch_hybrid_kv_comp_v2",
    "patch_model_kv_comp_v2",
    "prefill_chunked",
    "unpatch_hybrid_kv_comp_v2",
    "unpatch_model_kv_comp_v2",
]
