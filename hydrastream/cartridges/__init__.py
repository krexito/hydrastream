"""Pluggable `HydraStream` cartridges: Base Bus, Vault, Multi-Vault, Warp, and TTT-RSI."""

from hydrastream.cartridges.async_tools import (
    AsyncToolCartridge,
    AsyncToolRuntime,
    AsyncToolTrace,
    ResidualCartridgeAdapter,
    ToolAction,
    generate_async_tool_dataset,
    parse_async_actions,
)
from hydrastream.cartridges.base import (
    NativeBusWrapper,
    RMSNorm,
    SideTransformerBlock,
    SplitPassBus,
)
from hydrastream.cartridges.lifelong_sleep import (
    LifelongRFFSleep,
    MultiVolumeLifelongSleep,
    SealedVolume,
    quantize_2bit_group,
    sketch_cov_lowrank_2bit,
    svd_denoise_2bit,
)
from hydrastream.cartridges.multi_vault import MultiVaultWrapper
from hydrastream.cartridges.one_million_context import (
    INDEXKV_PROFILES,
    OneMillionContextCartridge,
    OneMillionContextConfig,
    OneMillionSpanIndex,
    PackedKIVICache,
    PackedKIVITensor,
    TemporalHippoAdapter,
    build_autobit_kv_schedule,
    calibrate_autobit_kv,
    kivi_quantize_kv_tensor,
    quantize_past_key_values_kivi,
)
from hydrastream.cartridges.ttt_rsi import build_generation_schedule, compute_unsupervised_maj_rewards, extract_gsm8k_num
from hydrastream.cartridges.vault import HydraStreamVault, SharpKVMemoryBank, VaultWrapper
from hydrastream.cartridges.vault_v2 import (
    HydraStreamVaultV2,
    MergeableHLL,
    PermanentSleepAdapter,
    SalienceGate,
    VaultV2QueryResult,
    pack_ext_rabitq_2bit,
    unpack_ext_rabitq_2bit,
)
from hydrastream.cartridges.warp import EarlyExitSignal, HydraStreamWarp, WarpPhysicalWrapper

__all__ = [
    "AsyncToolCartridge",
    "AsyncToolRuntime",
    "AsyncToolTrace",
    "ResidualCartridgeAdapter",
    "ToolAction",
    "parse_async_actions",
    "generate_async_tool_dataset",
    "RMSNorm",
    "SideTransformerBlock",
    "SplitPassBus",
    "NativeBusWrapper",
    "SharpKVMemoryBank",
    "HydraStreamVault",
    "VaultWrapper",
    "HydraStreamVaultV2",
    "SalienceGate",
    "MergeableHLL",
    "PermanentSleepAdapter",
    "VaultV2QueryResult",
    "pack_ext_rabitq_2bit",
    "unpack_ext_rabitq_2bit",
    "LifelongRFFSleep",
    "MultiVolumeLifelongSleep",
    "SealedVolume",
    "quantize_2bit_group",
    "svd_denoise_2bit",
    "sketch_cov_lowrank_2bit",
    "MultiVaultWrapper",
    "INDEXKV_PROFILES",
    "OneMillionContextConfig",
    "TemporalHippoAdapter",
    "OneMillionSpanIndex",
    "OneMillionContextCartridge",
    "PackedKIVITensor",
    "PackedKIVICache",
    "kivi_quantize_kv_tensor",
    "quantize_past_key_values_kivi",
    "build_autobit_kv_schedule",
    "calibrate_autobit_kv",
    "EarlyExitSignal",
    "HydraStreamWarp",
    "WarpPhysicalWrapper",
    "extract_gsm8k_num",
    "compute_unsupervised_maj_rewards",
    "build_generation_schedule",
]
