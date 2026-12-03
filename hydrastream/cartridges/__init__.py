"""Pluggable `HydraStream` cartridges: Base Bus, Vault, Multi-Vault, Warp, and TTT-RSI."""

from hydrastream.cartridges.base import NativeBusWrapper, RMSNorm, SideTransformerBlock, SplitPassBus
from hydrastream.cartridges.multi_vault import MultiVaultWrapper
from hydrastream.cartridges.ttt_rsi import build_generation_schedule, compute_unsupervised_maj_rewards, extract_gsm8k_num
from hydrastream.cartridges.vault import HydraStreamVault, SharpKVMemoryBank, VaultWrapper
from hydrastream.cartridges.warp import EarlyExitSignal, HydraStreamWarp, WarpPhysicalWrapper

__all__ = [
    "RMSNorm",
    "SideTransformerBlock",
    "SplitPassBus",
    "NativeBusWrapper",
    "SharpKVMemoryBank",
    "HydraStreamVault",
    "VaultWrapper",
    "MultiVaultWrapper",
    "EarlyExitSignal",
    "HydraStreamWarp",
    "WarpPhysicalWrapper",
    "extract_gsm8k_num",
    "compute_unsupervised_maj_rewards",
    "build_generation_schedule",
]
