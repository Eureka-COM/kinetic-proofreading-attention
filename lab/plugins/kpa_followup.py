"""Opt-in attention controls for the V3 BPE runner."""
from torch.utils.checkpoint import checkpoint

from lab.kpa_controls import ControlledAttention
from lab.registry import register_idea


class _CheckpointedControl(ControlledAttention):
    def forward(self, x):
        if self.training and x.size(1) >= 256 and self.flash_variant is None:
            return checkpoint(super().forward, x, use_reentrant=False)
        return super().forward(x)


@register_idea("KPA-DOT", "部分RoPEのSDPA", "Ablation", slot="Attention")
def dot(cfg, layer_idx=0):
    return ControlledAttention(cfg, "dot")


@register_idea("KPA-GATE", "部分RoPEのヘッド別出力ゲート", "Ablation", slot="Attention")
def gate(cfg, layer_idx=0):
    return ControlledAttention(cfg, "gate")


@register_idea("KPA-DOT-FIXED", "部分RoPEのSDPAと位置別固定倍率", "Ablation", slot="Attention")
def dot_fixed(cfg, layer_idx=0):
    return ControlledAttention(cfg, "dot_fixed")


@register_idea("KPA-PROOF-FIXED", "多段照合と位置別固定倍率", "Ablation", slot="Attention")
def proof_fixed(cfg, layer_idx=0):
    return _CheckpointedControl(cfg, "proof_fixed")


@register_idea("KPA-RECENT16", "全履歴SDPAと直近16件から推定した倍率", "Ablation", slot="Attention")
def recent(cfg, layer_idx=0):
    return _CheckpointedControl(cfg, "dot_recent16")


@register_idea("KPA-MATCHED", "多段照合と動的倍率・共通QKV初期値", "Ablation", slot="Attention")
def matched(cfg, layer_idx=0):
    return _CheckpointedControl(cfg, "kpa")
