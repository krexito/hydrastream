"""Zero-Train Cross-Model Weight-to-Weight Translation (`hydrastream.translators`)."""
from hydrastream.translators.align import (
    SubspaceAlignment,
    fit_lmhead_alignment,
    fit_platonic_pca,
    fit_read_alignment,
    match_shared_vocab_tokens,
    match_word_boundary_offsets,
    rms_norm_unit,
    solve_procrustes,
    solve_ridge,
)
from hydrastream.translators.operators import (
    DoublePlatonicCartridge,
    LinearSkillOperator,
    TokenWiseSwiGLUBlock,
    transplant_kv_bank,
)

__all__ = [
    "SubspaceAlignment",
    "rms_norm_unit",
    "solve_ridge",
    "solve_procrustes",
    "fit_platonic_pca",
    "fit_read_alignment",
    "fit_lmhead_alignment",
    "match_shared_vocab_tokens",
    "match_word_boundary_offsets",
    "transplant_kv_bank",
    "LinearSkillOperator",
    "TokenWiseSwiGLUBlock",
    "DoublePlatonicCartridge",
]
