"""fusion-gateway: an OpenAI-compatible gateway that fuses N generations into one answer."""

from .adaptive import ADAPTIVE_PANEL, adaptive_fuse, adaptive_fuse_messages
from .answers import extract_answer, proposals_agree
from .core import (JUDGE_ANALYSIS_INSTRUCTIONS, JUDGE_SYSTEM, ChatResult,
                   FusionResult, Role, build_judge_messages,
                   build_judge_prompt, build_proposer_messages,
                   distinct_fusion_roles, fuse, fuse_messages,
                   fuse_single_dispatch, http_transport, http_transport_n,
                   self_fusion_roles, solo, strip_reasoning, synthesize)
from .gateway import GatewayConfig, make_server, parse_model_alias, serve

__version__ = "0.1.0"

__all__ = [
    "ChatResult", "FusionResult", "Role",
    "fuse", "fuse_messages", "fuse_single_dispatch", "solo", "synthesize",
    "adaptive_fuse", "adaptive_fuse_messages", "ADAPTIVE_PANEL",
    "self_fusion_roles", "distinct_fusion_roles",
    "build_proposer_messages", "build_judge_prompt", "build_judge_messages",
    "JUDGE_SYSTEM", "JUDGE_ANALYSIS_INSTRUCTIONS",
    "http_transport", "http_transport_n", "strip_reasoning",
    "extract_answer", "proposals_agree",
    "GatewayConfig", "make_server", "serve", "parse_model_alias",
]
