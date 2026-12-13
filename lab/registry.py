from dataclasses import dataclass
from typing import Callable, Dict, Optional, Any


@dataclass
class PluginSpec:
    idea_id: str
    title_ja: str
    component: str  # Display component (Attention | Memory_KV | Residual_Topology | Inference_Dynamics | ...)
    slot: str       # Insertion slot in NovelLabLM (Attention | Memory_KV | Block | FFN | Residual_Topology | Inference_Dynamics | Learning_Rule)
    builder: Callable[..., Any]
    notes: str = ""


REGISTRY: Dict[str, PluginSpec] = {}


def register_idea(idea_id: str, title_ja: str, component: str, slot: Optional[str] = None, notes: str = ""):
    def deco(fn: Callable[..., Any]):
        REGISTRY[idea_id] = PluginSpec(
            idea_id=idea_id,
            title_ja=title_ja,
            component=component,
            slot=slot or component,
            builder=fn,
            notes=notes,
        )
        return fn
    return deco


def load_all_plugins():
    from lab.plugins import (
        attn_block_inf_ideas,
        memory_kv_ideas,
        v3_iso_ablations,
        kpa_followup,
    )
    return REGISTRY


def list_idea_ids(include_baseline: bool = True):
    load_all_plugins()
    ids = sorted(REGISTRY.keys())
    return (["BASELINE"] + ids) if include_baseline else ids
