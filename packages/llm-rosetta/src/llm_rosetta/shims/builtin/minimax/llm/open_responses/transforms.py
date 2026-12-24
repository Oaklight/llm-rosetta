"""MiniMax Responses transforms: the per-model sampling-field policy only."""

from llm_rosetta.shims.builtin.minimax._sampling import sampling_transforms

post_ir_transforms = sampling_transforms
