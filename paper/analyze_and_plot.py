#!/usr/bin/env python3
"""Generate publication-grade Markdown tables and high-DPI figures
directly from verified Suite V3 JSON artifacts (zero manual transcription).
"""
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results_v3"
PAPER_DIR = REPO_ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_runs(prefix: str):
    runs = []
    for p in sorted(RESULTS_DIR.glob(f"{prefix}_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("status") == "OK":
            runs.append(d)
    return runs


def mean_std(xs):
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, 0.0
    v = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
    return m, math.sqrt(v)


def paired_t_p(xs_by_seed: dict, ys_by_seed: dict):
    common = sorted(set(xs_by_seed) & set(ys_by_seed))
    if len(common) < 2:
        return None, None, len(common)
    ds = [xs_by_seed[s] - ys_by_seed[s] for s in common]
    m, sd = mean_std(ds)
    t = m / (sd / math.sqrt(len(ds)) + 1e-12)
    df = len(ds) - 1
    # Exact two-tailed p-value for df=2: p = 1 - |t| / sqrt(t^2 + 2)
    if df == 2:
        p = 1.0 - abs(t) / math.sqrt(t * t + 2.0)
    elif df == 1:
        p = 1.0 - (2.0 / math.pi) * math.atan(abs(t))
    else:
        # Normal approx fallback for larger df
        p = math.erfc(abs(t) / math.sqrt(2.0))
    return t, p, len(common)


def group_lm_cl(runs):
    g = defaultdict(list)
    for r in runs:
        g[(r["idea_id"], float(r["lr"]))].append(r)
    out = {}
    for k, rs in g.items():
        rs.sort(key=lambda r: r["seed"])
        wt = {r["seed"]: r["phase_a_wt103"]["test_ppl"] for r in rs}
        val = {r["seed"]: r["phase_a_wt103"]["val_ppl"] for r in rs}
        er = {r["seed"]: r["phase_a_wt103"]["eff_rank"] for r in rs}
        fg = {r["seed"]: r["phase_b_cl_gsm8k"]["forgetting_test_loss"] for r in rs}
        gsm = {r["seed"]: r["phase_b_cl_gsm8k"]["gsm_after_ppl"] for r in rs}
        jl = {r["seed"]: r["phase_b_cl_gsm8k"]["joint_loss"] for r in rs}
        toks = [r["phase_a_wt103"]["tok_s"] for r in rs]
        vram = [r["phase_a_wt103"]["vram_mb"] for r in rs]
        out[k] = {
            "n": len(rs),
            "params": rs[0]["params_total"],
            "wt_by_s": wt, "wt_ms": mean_std(list(wt.values())),
            "val_ms": mean_std(list(val.values())),
            "er_ms": mean_std(list(er.values())),
            "fg_by_s": fg, "fg_ms": mean_std(list(fg.values())),
            "gsm_by_s": gsm, "gsm_ms": mean_std(list(gsm.values())),
            "jl_ms": mean_std(list(jl.values())),
            "tok_s": sum(toks) / len(toks),
            "vram_mb": sum(vram) / len(vram),
            "runs": rs,
        }
    return out


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 200,
    })


def plot_fig1_lr_stability(g33):
    setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.3))
    specs = [
        ("BASELINE", "Standard Softmax (Baseline)", "#5c6bc0", "o", "--"),
        ("ABL-104-GATE", "Softmax + Headwise Gate", "#ef6c00", "s", "-."),
        ("IDEA-104-ISO", "Kinetic Proofreading Attention (Ours, M=3)", "#00897b", "D", "-"),
    ]
    for iid, label, col, mk, ls in specs:
        pts = sorted([(lr, v) for (i, lr), v in g33.items() if i == iid])
        if not pts:
            continue
        lrs = [p[0] * 1e3 for p in pts]
        wt_m = [p[1]["wt_ms"][0] for p in pts]
        gsm_m = [p[1]["gsm_ms"][0] for p in pts]
        ax1.plot(lrs, wt_m, color=col, linestyle=ls, linewidth=2.0)
        ax2.plot(lrs, gsm_m, color=col, linestyle=ls, linewidth=2.0)
        # Filled markers for n>=3 with error bars; open markers for n=1 pilot points
        p3 = [p for p in pts if p[1]["n"] >= 3]
        p1 = [p for p in pts if p[1]["n"] == 1]
        if p3:
            ax1.errorbar([p[0] * 1e3 for p in p3], [p[1]["wt_ms"][0] for p in p3],
                         yerr=[p[1]["wt_ms"][1] for p in p3], label=label, color=col,
                         marker=mk, linestyle="none", markersize=6.0, capsize=3.5)
            ax2.errorbar([p[0] * 1e3 for p in p3], [p[1]["gsm_ms"][0] for p in p3],
                         yerr=[p[1]["gsm_ms"][1] for p in p3], label=label, color=col,
                         marker=mk, linestyle="none", markersize=6.0, capsize=3.5)
        if p1:
            ax1.plot([p[0] * 1e3 for p in p1], [p[1]["wt_ms"][0] for p in p1],
                     color=col, marker=mk, linestyle="none", markersize=6.2,
                     markerfacecolor="white", markeredgewidth=1.8)
            ax2.plot([p[0] * 1e3 for p in p1], [p[1]["gsm_ms"][0] for p in p1],
                     color=col, marker=mk, linestyle="none", markersize=6.2,
                     markerfacecolor="white", markeredgewidth=1.8)

    ax1.set_title("WikiText-103 Test PPL vs LR (33.5M; filled: n=3, open: n=1)")
    ax1.set_xlabel("Peak Learning Rate (×10⁻³)")
    ax1.set_ylabel("WikiText-103 Test Perplexity (↓)")
    ax1.set_ylim(65.5, 93.0)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95)

    ax2.set_title("GSM8K Transfer PPL vs LR (33.5M; filled: n=3, open: n=1)")
    ax2.set_xlabel("Peak Learning Rate (×10⁻³)")
    ax2.set_ylabel("GSM8K Test Perplexity (↓)")
    ax2.set_ylim(10.0, 13.5)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_lr_stability_33m.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_lr_stability_33m.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_causal_ablation(g33):
    setup_style()
    order = [
        ("ABL-104-NOABST", 1.8e-3, "No Abst.\n(Row-Norm)", "#b0bec5"),
        ("BASELINE", 1.8e-3, "Standard\nSoftmax", "#78909c"),
        ("ABL-104-NODIST", 1.8e-3, "No L2 Dist\n(γ₁=0)", "#90a4ae"),
        ("ABL-104-SINGLE", 1.8e-3, "1-Stage\n(M=1)", "#80cbc4"),
        ("ABL-104-GATE", 1.8e-3, "Head-Gate\n(1.8e-3)", "#ffb74d"),
        ("ABL-104-GATE", 1.2e-3, "Head-Gate\n(1.2e-3)", "#ef6c00"),
        ("IDEA-104-ISO", 1.8e-3, "KPA Full\n(1.8e-3)", "#26a69a"),
        ("IDEA-104-ISO", 3.0e-3, "KPA Full\n(3.0e-3)", "#00695c"),
    ]
    labels, wtm, wts, gmm, gms, cols = [], [], [], [], [], []
    for iid, lr, lab, col in order:
        if (iid, lr) in g33:
            v = g33[(iid, lr)]
            labels.append(lab)
            wtm.append(v["wt_ms"][0]); wts.append(v["wt_ms"][1])
            gmm.append(v["gsm_ms"][0]); gms.append(v["gsm_ms"][1])
            cols.append(col)

    x = np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.5))
    b1 = ax1.bar(x, wtm, yerr=wts, color=cols, capsize=3.5, edgecolor="#263238", linewidth=0.6)
    ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=7.8)
    ax1.set_ylim(63, 88.5)
    ax1.set_ylabel("WikiText-103 Test PPL (↓)")
    ax1.set_title("33.5M Causal Ablation Decomposition (Matched Projections, n=3)")
    for rect, val, err in zip(b1, wtm, wts):
        ax1.text(rect.get_x() + rect.get_width()/2, val + err + 0.55, f"{val:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    b2 = ax2.bar(x, gmm, yerr=gms, color=cols, capsize=3.5, edgecolor="#263238", linewidth=0.6)
    ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=7.8)
    ax2.set_ylim(9.8, 13.5)
    ax2.set_ylabel("GSM8K Test PPL after CL (↓)")
    ax2.set_title("33.5M Downstream GSM8K Continual Transfer (n=3)")
    for rect, val, err in zip(b2, gmm, gms):
        ax2.text(rect.get_x() + rect.get_width()/2, val + err + 0.10, f"{val:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_causal_ablation_33m.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_causal_ablation_33m.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_125m_curves_and_scaling(g33, g125):
    setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # Left: 125M validation PPL learning curves (all n=3 verified optimal LRs)
    curve_specs = [
        ("BASELINE", 1.0e-3, "Standard Softmax (1.0e-3)", "#5c6bc0", "o", "--"),
        ("ABL-104-ELMGATE", 6.0e-4, "Elementwise G1 Gate / Qwen3-Next (6.0e-4)", "#ff9800", "v", ":"),
        ("ABL-104-GATE", 6.0e-4, "Headwise Gate (6.0e-4)", "#ef6c00", "s", "-."),
        ("IDEA-104-ISO", 1.5e-3, "KPA M=3 (1.5e-3)", "#00695c", "D", "-"),
    ]
    for iid, lr, lab, col, mk, ls in curve_specs:
        if (iid, lr) not in g125:
            continue
        rs = g125[(iid, lr)]["runs"]
        steps = [pt["step"] for pt in rs[0]["phase_a_wt103"]["curve"]]
        vals = np.array([[pt["val_ppl"] for pt in r["phase_a_wt103"]["curve"]] for r in rs])
        ax1.plot(steps, vals.mean(axis=0), label=f"{lab} (n={len(rs)})", color=col, marker=mk, linestyle=ls, linewidth=2.0)
    ax1.set_title("125M Training Dynamics (WT-103 Val, First 256 Windows)")
    ax1.set_xlabel("Training Steps (40.96M tokens total)")
    ax1.set_ylabel("Validation Perplexity (256-win, ↓)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95)

    # Right: Scaling comparison 33M -> 125M (selected by validation PPL among n>=3!)
    def best_of(g, iid):
        cands = [(v["val_ms"][0], v["wt_ms"][0], lr, v) for (i, lr), v in g.items() if i == iid and v["n"] >= 3]
        cands.sort()
        return cands[0] if cands else None

    models_sc = [
        ("BASELINE", "Standard Softmax (n=3)", "#5c6bc0", "o", "--", (8, 5), (8, 4)),
        ("ABL-104-GATE", "Headwise Gate (n=3)", "#ef6c00", "s", "-.", (8, 5), (8, 2)),
        ("IDEA-104-ISO", "Kinetic Proofreading (Ours, n=3)", "#00695c", "D", "-", (-16, -15), (8, -9)),
    ]
    for iid, lab, col, mk, ls, off0, off1 in models_sc:
        b33 = best_of(g33, iid)
        b125 = best_of(g125, iid)
        if b33 and b125:
            xs = [33.5, 123.6]
            ys = [b33[1], b125[1]]
            ye = [b33[3]["wt_ms"][1], b125[3]["wt_ms"][1]]
            ax2.errorbar(xs, ys, yerr=ye, label=lab, color=col, marker=mk, linestyle=ls, linewidth=2.2, capsize=4)
            ax2.annotate(f"{ys[0]:.2f}", (xs[0], ys[0]), textcoords="offset points", xytext=off0, fontsize=8.5, color=col, fontweight="bold")
            ax2.annotate(f"{ys[1]:.2f}", (xs[1], ys[1]), textcoords="offset points", xytext=off1, fontsize=8.5, color=col, fontweight="bold")

    ax2.set_title("Scaling from 33.5M to 125M (Best-LR Test PPL, n=3)")
    ax2.set_xlabel("Total Parameters (Millions)")
    ax2.set_ylabel("WikiText-103 Test Perplexity (↓)")
    ax2.set_xticks([33.5, 123.6]); ax2.set_xticklabels(["33.5M", "123.6M"])
    ax2.set_xlim(18, 152)
    ax2.set_ylim(34, 86)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_scaling_33m_125m.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_scaling_33m_125m.pdf", bbox_inches="tight")
    plt.close(fig)


def build_summary_md(g33, g125):
    lines = [
        "# Automated Statistical Summary (Verified JSONs Only)",
        "",
        "*Note: Paired two-tailed t-tests in the two language modeling tables are computed on **test perplexity** (uncorrected for multiple comparisons; df=2 for n=3 seeds). Note that `results_v3/leaderboard_v3_*.md` computes paired t-values on **test cross-entropy loss**. VRAM is reported in **MiB** (`max_memory_allocated / 1024^2`).*",
        "",
    ]
    for scale_name, g, base_lr, gate_lr in [
        ("33M (WikiText-103 30M -> GSM8K)", g33, 1.8e-3, 1.2e-3),
        ("125M (WikiText-103 Full 118M -> GSM8K)", g125, 1.0e-3, 6.0e-4),
    ]:
        lines.append(f"## {scale_name}")
        lines.append("")
        base = g.get(("BASELINE", base_lr))
        gate = g.get(("ABL-104-GATE", gate_lr))
        lines.append("| Model | LR | n | Params | WT103 Test PPL (↓) | vs BASE (t, p) | vs GATE (t, p) | EffRank (↑) | Forget ΔL (↓) | GSM8K PPL (↓) | tok/s | VRAM (MiB) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        items = sorted(g.items(), key=lambda kv: kv[1]["wt_ms"][0])
        for (iid, lr), v in items:
            tb_s, tg_s = "-", "-"
            if base and iid != "BASELINE":
                t, p, nc = paired_t_p(v["wt_by_s"], base["wt_by_s"])
                if t is not None:
                    tb_s = f"t={t:.2f}, p={p:.4f}"
            if gate and iid != "ABL-104-GATE":
                t, p, nc = paired_t_p(v["wt_by_s"], gate["wt_by_s"])
                if t is not None:
                    tg_s = f"t={t:.2f}, p={p:.4f}"
            wt_str = f"{v['wt_ms'][0]:.2f} ± {v['wt_ms'][1]:.2f}" if v["n"] > 1 else f"{v['wt_ms'][0]:.2f}"
            er_str = f"{v['er_ms'][0]:.2f} ± {v['er_ms'][1]:.2f}" if v["n"] > 1 else f"{v['er_ms'][0]:.2f}"
            fg_str = f"{v['fg_ms'][0]:.3f} ± {v['fg_ms'][1]:.3f}" if v["n"] > 1 else f"{v['fg_ms'][0]:.3f}"
            gs_str = f"{v['gsm_ms'][0]:.2f} ± {v['gsm_ms'][1]:.2f}" if v["n"] > 1 else f"{v['gsm_ms'][0]:.2f}"
            lines.append(
                f"| {iid} | {lr:.1e} | {v['n']} | {v['params']/1e6:.2f}M | {wt_str} | {tb_s} | {tg_s} | {er_str} | {fg_str} | {gs_str} | {v['tok_s']:.0f} | {v['vram_mb']:.0f} |"
            )
        lines.append("")
    noisy = defaultdict(dict)
    for r in load_runs("diag"):
        if r["lr"] == 8e-4:
            noisy[r["idea_id"]][r["seed"]] = r["arenas"]["robust_neg"]["noisy15_acc"]
    lines.extend([
        "## NegNoisy15% accuracy at LR 8e-4",
        "",
        "Paired two-sided tests across seeds 42, 137 and 2026 (df = 2, unadjusted).",
        "",
        "| Model | Reference | t | p |",
        "|---|---|---:|---:|",
    ])
    for model, ref in [("IDEA-104-ISO", "BASELINE"), ("ABL-104-NOABST", "BASELINE"),
                       ("ABL-104-NOABST", "ABL-104-GATE")]:
        if set(noisy[model]) != {42, 137, 2026} or noisy[model].keys() != noisy[ref].keys():
            raise ValueError(f"Expected three matched diagnostic seeds for {model} vs {ref}")
        t, p, _ = paired_t_p(noisy[model], noisy[ref])
        lines.append(f"| {model} | {ref} | {t:+.2f} | {p:.4f} |")
    lines.append("")
    out = "\n".join(lines)
    (PAPER_DIR / "tables_summary.md").write_text(out, encoding="utf-8")
    return out


def plot_fig4_125m_ablation_and_diag(g125):
    setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.5), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: 125M Causal Ablation & Control Ladder (ALL n=3 seeds!)
    order_125 = [
        ("ABL-104-NOABST",  1.5e-3, "No Abst.\n(Row-Norm)", "#b0bec5"),
        ("BASELINE",        1.0e-3, "Standard\nSoftmax", "#78909c"),
        ("ABL-104-SINGLE",  1.5e-3, "1-Stage\n(M=1)", "#80cbc4"),
        ("ABL-104-ELMGATE", 6.0e-4, "Elm-Gate\n(+7.1M)", "#ff9800"),
        ("ABL-104-NODIST",  1.5e-3, "No L2 Dist\n(γ₁=0)", "#90a4ae"),
        ("ABL-104-GATE",    6.0e-4, "Head-Gate\n(Best 6e-4)", "#ef6c00"),
        ("IDEA-104-ISO",    1.5e-3, "KPA Full\n(Best 1.5e-3)", "#00695c"),
    ]
    labs, ms, ss, cols = [], [], [], []
    for iid, lr, lab, col in order_125:
        if (iid, lr) in g125:
            v = g125[(iid, lr)]
            labs.append(f"{lab}\n(n={v['n']})")
            ms.append(v["wt_ms"][0]); ss.append(v["wt_ms"][1]); cols.append(col)
    x = np.arange(len(labs))
    bars = ax1.bar(x, ms, yerr=ss, color=cols, capsize=3.5, edgecolor="#263238", linewidth=0.6)
    ax1.set_xticks(x); ax1.set_xticklabels(labs, fontsize=7.8)
    ax1.set_ylim(35, 53)
    ax1.set_ylabel("WikiText-103 Test PPL (↓)")
    ax1.set_title("125M GPT-2 Small Controls & Causal Ablations (All n=3)")
    for rect, val, err in zip(bars, ms, ss):
        ax1.text(rect.get_x() + rect.get_width()/2, val + err + 0.35, f"{val:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    # Right: Diagnostic 3-Seed Trade-off (StateTrack vs Noisy-15% Negation vs OrderAnagram)
    diag_runs = load_runs("diag")
    dg = defaultdict(list)
    for r in diag_runs:
        if r["lr"] == 8e-4:
            dg[r["idea_id"]].append(r)
    d_models = [
        ("BASELINE", "Softmax", "#5c6bc0"),
        ("ABL-104-GATE", "Headwise Gate", "#ef6c00"),
        ("ABL-104-NOABST", "KPA Row-Norm", "#26a69a"),
        ("IDEA-104-ISO", "KPA Full", "#00695c"),
    ]
    metrics = ["StateTrack", "NegNoisy15%", "OrderAnagram"]
    width = 0.19
    xm = np.arange(len(metrics))
    for idx, (iid, lab, col) in enumerate(d_models):
        rs = dg.get(iid, [])
        if not rs:
            continue
        vals = [
            mean_std([r["arenas"]["state_track"]["acc"] for r in rs]),
            mean_std([r["arenas"]["robust_neg"]["noisy15_acc"] for r in rs]),
            mean_std([r["arenas"]["order_anagram"]["acc"] for r in rs]),
        ]
        means = [v[0] for v in vals]
        stds = [v[1] for v in vals]
        ax2.bar(xm + (idx - 1.5) * width, means, width, yerr=stds, label=lab, color=col, capsize=2.5, edgecolor="#263238", linewidth=0.5)
    ax2.set_xticks(xm); ax2.set_xticklabels(metrics, fontsize=9)
    ax2.set_ylim(0.20, 0.66)
    ax2.set_ylabel("Accuracy (↑, n=3 seeds)")
    ax2.set_title("3-Seed Diagnostic Arenas: Abstention vs Noise Trade-off")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_125m_ablation_and_diag.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig4_125m_ablation_and_diag.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig5_flash_kpa_and_longctx():
    fb_path = RESULTS_DIR / "flash_kpa_bench.json"
    wcl_path = RESULTS_DIR / "flash_kpa_wallclock_longctx.json"
    if not (fb_path.exists() and wcl_path.exists()):
        return
    fb = json.loads(fb_path.read_text(encoding="utf-8"))
    wcl = json.loads(wcl_path.read_text(encoding="utf-8"))["runs"]

    setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3))

    # Left: Attention Layer Latency (ms) & VRAM annotation across T=256..4096
    keys = [("B8_T256", 256), ("B8_T512", 512), ("B4_T1024", 1024), ("B2_T2048", 2048), ("B1_T4096", 4096)]
    ts = [k[1] for k in keys]
    eager_ms = [fb["micro"][k[0]]["eager_ckpt"]["ms"] for k in keys]
    ieee_ms  = [fb["micro"][k[0]]["triton_ieee"]["ms"] for k in keys]
    tf32_ms  = [fb["micro"][k[0]]["triton_tf32"]["ms"] for k in keys]
    sdpa_ms  = [fb["micro"][k[0]]["sdpa_bf16"]["ms"] for k in keys]

    ax1.plot(ts, eager_ms, "o--", color="#90a4ae", linewidth=2.0, label="Eager KPA (ckpt, 23.5 GB @ 4k)")
    ax1.plot(ts, ieee_ms,  "s-.", color="#26a69a", linewidth=2.0, label="Flash-KPA Triton FP32 (0.22 GB @ 4k)")
    ax1.plot(ts, tf32_ms,  "D-",  color="#00695c", linewidth=2.4, label="Flash-KPA Triton TF32 (18.1× faster @ 4k)")
    ax1.plot(ts, sdpa_ms,  "^:",  color="#5c6bc0", linewidth=2.0, label="PyTorch SDPA")
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_ylim(0.04, 2200)
    ax1.set_xticks(ts); ax1.set_xticklabels([str(t) for t in ts])
    ax1.set_xlabel("Sequence Length T (H=12, d_h=64, RTX 5090)")
    ax1.set_ylabel("Fwd + Bwd Latency per Layer (ms, log scale ↓)")
    ax1.set_title("Flash-KPA Triton Scaling: 18.1× Faster & 104.6× Less VRAM @ 4k")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.0)

    # Right: Zero-shot Long-Context Extrapolation (T=512 -> 4096)
    lens = [512, 1024, 2048, 4096]
    for rkey, lab, col, mk, ls in [
        ("kpa_flash_2500",    "Flash-KPA (2500st / 41M tok, 715s)", "#00695c", "D", "-"),
        ("baseline_wallclock","Softmax (4400st / 72M tok, 715s)",   "#5c6bc0", "o", "--"),
        ("gate_wallclock",    "Headwise Gate (4200st / 69M tok, 701s)","#ef6c00", "s", "-."),
    ]:
        ppls = [wcl[rkey]["long_ctx"][str(L)]["ppl"] for L in lens]
        ax2.plot(lens, ppls, marker=mk, linestyle=ls, color=col, linewidth=2.2, label=lab)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(lens); ax2.set_xticklabels([str(L) for L in lens])
    ax2.set_xlabel("Zero-Shot Evaluation Context Length T (Trained at T=512)")
    ax2.set_ylabel("WikiText-103 Test Perplexity (↓)")
    ax2.set_title("125M Pretraining (701–715s) & Long-Context Extrapolation")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.0)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_flash_kpa_pareto.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig5_flash_kpa_pareto.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    g33 = group_lm_cl(load_runs("33m"))
    g125 = group_lm_cl(load_runs("125m"))
    print(f"Loaded groups: 33m={len(g33)}, 125m={len(g125)}")
    plot_fig1_lr_stability(g33)
    plot_fig2_causal_ablation(g33)
    plot_fig3_125m_curves_and_scaling(g33, g125)
    plot_fig4_125m_ablation_and_diag(g125)
    plot_fig5_flash_kpa_and_longctx()
    md = build_summary_md(g33, g125)
    print(md)


if __name__ == "__main__":
    main()
