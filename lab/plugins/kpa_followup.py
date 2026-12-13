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


def _constant(cfg, mode):
    # Use the same arithmetic mean over the entire configured window,
    # independent of the runtime prefix length.
    layer = _CheckpointedControl(cfg, mode) if mode == "proof_fixed" else ControlledAttention(cfg, mode)
    layer.fixed = layer.fixed.mean(dim=2, keepdim=True).expand_as(layer.fixed)
    return layer


@register_idea("KPA-DOT-CONST", "部分RoPEのSDPAと一定倍率", "Ablation", slot="Attention")
def dot_const(cfg, layer_idx=0):
    return _constant(cfg, "dot_fixed")


@register_idea("KPA-PROOF-CONST", "多段照合と一定倍率", "Ablation", slot="Attention")
def proof_const(cfg, layer_idx=0):
    return _constant(cfg, "proof_fixed")


@register_idea("KPA-PROOF", "多段照合のみ", "Ablation", slot="Attention")
def proof(cfg, layer_idx=0):
    return _CheckpointedControl(cfg, "proof")


@register_idea("KPA-DOT-MASS", "部分RoPEのSDPAと動的KPA倍率", "Ablation", slot="Attention")
def dot_mass(cfg, layer_idx=0):
    return _CheckpointedControl(cfg, "dot_mass")


@register_idea("KPA-SELF", "現在のキーで動的倍率を計算するSDPA", "Ablation", slot="Attention")
def local_self(cfg, layer_idx=0):
    from lab.kpa_local import LocalGainAttention
    return LocalGainAttention(cfg, "self")


@register_idea("KPA-NORM", "ゼロキーとクエリの距離で動的倍率を計算するSDPA", "Ablation", slot="Attention")
def local_norm(cfg, layer_idx=0):
    from lab.kpa_local import LocalGainAttention
    return LocalGainAttention(cfg, "norm")


@register_idea("KPA-MEAN", "接頭辞の平均統計で動的倍率を計算するSDPA", "Ablation", slot="Attention")
def local_mean(cfg, layer_idx=0):
    from lab.kpa_local import LocalGainAttention
    return LocalGainAttention(cfg, "mean")


@register_idea("KPA-NORM-FULL", "全次元RoPEのクエリノルム倍率", "Ablation", slot="Attention")
def norm_full(cfg, layer_idx=0):
    from lab.kpa_local import LocalGainAttention
    from lab.model import precompute_rope
    layer = LocalGainAttention(cfg, "norm")
    layer.full_rope = True
    layer.cos, layer.sin = precompute_rope(cfg.d_model // cfg.n_heads, cfg.max_seq_len)
    return layer


@register_idea("KPA-TANGENT", "初期感度を合わせたクエリノルムのシグモイドゲート", "Ablation", slot="Attention")
def tangent(cfg, layer_idx=0):
    from lab.kpa_local import TangentAttention
    return TangentAttention(cfg)
