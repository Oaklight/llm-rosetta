"""MiniMax Anthropic schema transforms.

Hoist and cache breakpoint injection are intrinsic to MessagesConverter; the
shim adds only the per-model sampling-field policy.
"""

from llm_rosetta.shims.builtin.minimax._sampling import sampling_transforms

post_ir_transforms = sampling_transforms
