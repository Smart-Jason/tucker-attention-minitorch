"""
Summary charts for the poster / final report (the tables turned into charts).

  python -m project.plot_summary
  python -m project.plot_summary --results results/final_<host> --out figures/summary

  quality.{png,pdf}         val loss and BLEU (95% CI) per model, grouped by cache size
  cache_memory.{png,pdf}    KV cache size at 32k context per model
  decode_speedup.{png,pdf}  measured decode speedup over MHA vs the cache-read bound
  kv_cache_effect.{png,pdf} time per generated token with / without the KV cache (MHA)
  cache_layout.{png,pdf}    schematic of what one token stores in the cache, to scale
  training_curves.{png,pdf} val loss per epoch, one panel per cache size
  decode_speedup_grid.{png,pdf}  speedup over MHA for every (batch, context) setting
  train_throughput.{png,pdf}     training tokens/s, fused and unfused
  decode_breakdown.{png,pdf}     decode step = fixed cost + part that grows with context
  table_*_rows.tex          LaTeX rows for the report's quality and decode tables

Colors follow the attention family, not the config (the axis labels name each model):
head sharing (MHA / GQA / MQA), Tucker, MLA. Rows that have no result yet are left out,
so rerunning after new runs finish just adds them.
"""
import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

N_LAYERS, BYTES = 4, 4
FAMILY_COLOR = {"sharing": "#2a78d6", "tucker": "#eb6834", "mla": "#1baf7a"}
FAMILY_LABEL = {"sharing": "MHA / GQA / MQA (shared heads)", "tucker": "Tucker", "mla": "MLA"}
INK, INK_2, GRID, SURFACE = "#1f1f1e", "#52514e", "#e4e3df", "#ffffff"

# every model we report, top to bottom, grouped by KV cache floats per token per layer
MODELS = [
    # (key, label, family, cache floats/token/layer)
    ("mha", "MHA", "sharing", 512),
    ("gqa:n_kv=2", "GQA (2 KV heads)", "sharing", 128),
    ("tucker:ranks=8,64,64", "Tucker (8,64,64)", "tucker", 128),
    ("tucker:ranks=8,128,64", "Tucker (8,128,64)", "tucker", 128),
    ("mla:d_c=128", "MLA (d_c=128)", "mla", 128),
    ("mqa", "MQA", "sharing", 64),
    ("tucker:ranks=8,128,32", "Tucker (8,128,32)", "tucker", 64),
    ("tucker:ranks=8,32,32", "Tucker (8,32,32)", "tucker", 64),
    ("tucker:ranks=4,32,32", "Tucker (4,32,32)", "tucker", 64),
    ("mla:d_c=64", "MLA (d_c=64)", "mla", 64),
    ("tucker:ranks=8,16,16", "Tucker (8,16,16)", "tucker", 32),
    ("tucker:ranks=8,192,16", "Tucker (8,192,16)", "tucker", 32),
    ("mla:d_c=32", "MLA (d_c=32)", "mla", 32),
]
GROUP_TITLE = {512: "Full cache", 128: "1/4 cache", 64: "1/8 cache", 32: "1/16 cache"}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.edgecolor": INK_2, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK_2, "ytick.color": INK, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})


def model_key(attn, attn_args):
    """'tucker' + ['ranks=8,64,64'] -> 'tucker:ranks=8,64,64'"""
    args = [a for a in attn_args if a]
    return attn + (":" + "/".join(args) if args else "")


def load_runs(runs_dir):
    out = {}
    for summ in glob.glob(os.path.join(runs_dir, "*_lr0.002_seed11111_fused", "summary.json")):
        ev = os.path.join(os.path.dirname(summ), "eval_test500.json")
        if not os.path.exists(ev):
            continue
        s, e = json.load(open(summ)), json.load(open(ev))
        key = model_key(s["args"]["attn"], s["args"].get("attn_arg") or [])
        out[key] = {"val_loss": e["val_loss"], "bleu": e["bleu"], "ci": e["bleu_ci95"],
                    "params": s["params_attn"] // N_LAYERS}
    return out


def load_decode(results_dir):
    """mean over rounds of decode_ms / nocache_ms per (model, batch, ctx)"""
    dec, noc = defaultdict(list), defaultdict(list)
    for path in glob.glob(os.path.join(results_dir, "e1_decode*.csv")):
        for r in csv.DictReader(open(path, newline="")):
            k = (model_key(r["attn"], r["attn_args"].split(";")), int(r["batch"]), int(r["ctx"]))
            dec[k].append(float(r["decode_ms"]))
            if r.get("nocache_ms"):
                noc[k].append(float(r["nocache_ms"]))
    mean = lambda v: sum(v) / len(v)
    return {k: mean(v) for k, v in dec.items()}, {k: mean(v) for k, v in noc.items()}


def clean(ax, grid_axis="x"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def rows_with_groups(models):
    """y positions top-down with a gap + header between cache groups"""
    ys, headers, y, last = {}, [], 0.0, None
    for key, label, fam, cache in models:
        if cache != last:
            if last is not None:
                y += 0.6
            headers.append((y, GROUP_TITLE[cache]))
            y += 0.9
            last = cache
        ys[key] = y
        y += 1.0
    return ys, headers, y


def family_legend(fig, families, marker="o", extra=(), ncol=None):
    """legend right above the plot area"""
    handles = [Line2D([], [], marker=marker, linestyle="", markersize=7, color=FAMILY_COLOR[f],
                      label=FAMILY_LABEL[f]) for f in families] + list(extra)
    top = max(ax.get_position().y1 for ax in fig.axes)
    fig.legend(handles=handles, loc="lower center", ncol=ncol or len(handles), frameon=False,
               bbox_to_anchor=(0.5, top + 0.01), handletextpad=0.3, columnspacing=1.4)


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(out, name + ".png"))


def setup_rows(ax, models, ys, headers, height):
    ax.set_ylim(height, -0.4)
    ax.set_yticks([ys[k] for k, *_ in models])
    ax.set_yticklabels([lbl for _, lbl, *_ in models])
    for y, title in headers:
        ax.text(-0.02, y, title, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontweight="bold", fontsize=8.5, color=INK_2)


# ---------------------------------------------------------------------------


def plot_quality(runs, out):
    models = [m for m in MODELS if m[0] in runs]
    ys, headers, height = rows_with_groups(models)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 0.24 * height + 0.9), sharey=True,
                                 gridspec_kw={"wspace": 0.08})
    mha = runs.get("mha")
    for key, label, fam, cache in models:
        r, c, y = runs[key], FAMILY_COLOR[fam], ys[key]
        a1.plot(r["val_loss"], y, "o", color=c, markersize=7, markeredgecolor="white", markeredgewidth=1)
        a1.text(r["val_loss"] + 0.008, y, f"{r['val_loss']:.3f}", va="center", fontsize=7.5, color=INK_2)
        a2.plot(r["ci"], [y, y], color=c, linewidth=2, solid_capstyle="round", alpha=0.45)
        a2.plot(r["bleu"], y, "o", color=c, markersize=7, markeredgecolor="white", markeredgewidth=1)
    if mha:
        for ax, v in ((a1, mha["val_loss"]), (a2, mha["bleu"])):
            ax.axvline(v, color=INK_2, linewidth=1, linestyle=(0, (3, 3)), zorder=0)
    a1.set_xlabel("Validation loss (lower is better)")
    a2.set_xlabel("BLEU with 95% CI (higher is better)")
    lo = min(r["val_loss"] for r in runs.values())
    hi = max(r["val_loss"] for r in runs.values())
    a1.set_xlim(lo - 0.04, hi + 0.06)
    for ax in (a1, a2):
        clean(ax)
    setup_rows(a1, models, ys, headers, height)
    a1.tick_params(axis="y", pad=4)
    family_legend(fig, [f for f in FAMILY_COLOR if any(m[2] == f for m in models)])
    save(fig, out, "quality")


def plot_cache_memory(out, ctx=32768, batch=32):
    models = MODELS
    ys, headers, height = rows_with_groups(models)
    fig, ax = plt.subplots(figsize=(4.6, 0.22 * height + 0.8))
    for key, label, fam, cache in models:
        gb = cache * BYTES * N_LAYERS * batch * ctx / 1e9
        ax.barh(ys[key], gb, height=0.72, color=FAMILY_COLOR[fam], edgecolor=SURFACE, linewidth=2)
        ax.text(gb + 0.12, ys[key], f"{gb:.1f} GB" if gb >= 1 else f"{gb * 1000:.0f} MB",
                va="center", fontsize=7.5, color=INK_2)
    ax.set_xlabel(f"KV cache at {ctx // 1024}k tokens (batch {batch}, {N_LAYERS} layers, fp32)")
    ax.set_xlim(0, 10)
    clean(ax)
    setup_rows(ax, models, ys, headers, height)
    family_legend(fig, list(FAMILY_COLOR), marker="s")
    save(fig, out, "cache_memory")


def plot_decode_speedup(dec, out, batch=32, ctx=1024):
    base = dec.get(("mha", batch, ctx))
    models = [m for m in MODELS if m[0] != "mha" and (m[0], batch, ctx) in dec]
    if not base or not models:
        print("decode_speedup: no data")
        return
    ys, headers, height = rows_with_groups(models)
    fig, ax = plt.subplots(figsize=(4.6, 0.24 * height + 0.9))
    for key, label, fam, cache in models:
        s, bound = base / dec[(key, batch, ctx)], 512 / cache
        ax.barh(ys[key], s, height=0.72, color=FAMILY_COLOR[fam], edgecolor=SURFACE, linewidth=2)
        ax.text(s + 0.2, ys[key], f"{s:.2f}×", va="center", fontsize=7.5, color=INK)
        ax.plot(bound, ys[key], marker="|", markersize=11, markeredgewidth=2, color=INK_2)
        ax.plot([s + 1.1, bound - 0.25], [ys[key]] * 2, color=GRID, linewidth=1, zorder=0)
    ax.axvline(1, color=INK_2, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(1, -0.45, "MHA = 1×", fontsize=7.5, color=INK_2, va="bottom", ha="center")
    ax.set_xlim(0, 17)
    ax.set_xticks([0, 2, 4, 8, 16])
    ax.set_xticklabels(["0", "2×", "4×", "8×", "16×"])
    ax.set_xlabel(f"Decoding speedup over MHA (batch {batch}, {ctx} tokens of context)")
    clean(ax)
    setup_rows(ax, models, ys, headers, height)
    fams = [f for f in FAMILY_COLOR if any(m[2] == f for m in models)]
    bound = Line2D([], [], marker="|", linestyle="", markersize=10, markeredgewidth=2,
                   color=INK_2, label="bound if only cache reads mattered")
    family_legend(fig, fams, marker="s", extra=[bound], ncol=2)
    save(fig, out, "decode_speedup")


def plot_kv_cache_effect(dec, noc, out, batch=8):
    ctxs = sorted(c for (k, b, c) in noc if k == "mha" and b == batch)
    if not ctxs:
        print("kv_cache_effect: no data")
        return
    without = [noc[("mha", batch, c)] / 1000 for c in ctxs]
    with_ = [dec[("mha", batch, c)] / 1000 for c in ctxs]
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ax.plot(ctxs, without, "-o", color=INK_2, linewidth=2, markersize=6, markeredgecolor="white")
    ax.plot(ctxs, with_, "-o", color=FAMILY_COLOR["sharing"], linewidth=2, markersize=6,
            markeredgecolor="white")
    ax.text(ctxs[-1], without[-1], f"  no cache: {without[-1]:.1f} s", va="center", color=INK, fontsize=8)
    ax.text(ctxs[-1], with_[-1] + 0.9, f"  KV cache: {with_[-1]:.2f} s\n  ({without[-1] / with_[-1]:.0f}× faster)",
            va="bottom", color=INK, fontsize=8)
    ax.set_xlim(0, ctxs[-1] * 1.02)
    ax.set_xticks(ctxs)
    ax.set_ylim(0, max(without) * 1.08)
    ax.set_xlabel("Tokens of context")
    ax.set_ylabel("Seconds per generated token")
    ax.set_title(f"MHA, batch {batch}", loc="left", fontsize=9, color=INK_2)
    clean(ax, grid_axis="y")
    save(fig, out, "kv_cache_effect")


def load_curves(runs_dir):
    """val loss after every epoch (first 1000 val sentences, what the training script logs)"""
    out = {}
    for summ in glob.glob(os.path.join(runs_dir, "*_lr0.002_seed11111_fused", "summary.json")):
        s = json.load(open(summ))
        key = model_key(s["args"]["attn"], s["args"].get("attn_arg") or [])
        rows = list(csv.DictReader(open(os.path.join(os.path.dirname(summ), "metrics.csv"))))
        out[key] = {"epoch": [int(r["epoch"]) for r in rows],
                    "val": [float(r["val_loss"]) for r in rows],
                    "val1000": s["final_val_loss"], "bleu100": s.get("bleu")}
    return out


def load_train(results_dir, seq=256):
    """tokens/s per (model, fused), mean over rounds"""
    acc = defaultdict(list)
    for path in glob.glob(os.path.join(results_dir, "e2_train*.csv")):
        for r in csv.DictReader(open(path, newline="")):
            if int(r["seq"]) == seq:
                k = (model_key(r["attn"], r["attn_args"].split(";")), int(r["fused"]))
                acc[k].append(float(r["tokens_per_s"]))
    return {k: sum(v) / len(v) for k, v in acc.items()}


def relative_train(train):
    """throughput relative to fused MHA of the same session (all variants measured together)"""
    base = train.get(("mha", 1))
    return {k: v / base for k, v in train.items()} if base else {}


def spread_labels(ys, gap):
    """push label positions apart (sorted) so they are at least `gap` apart"""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for a, b in zip(order, order[1:]):
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out


TUCKER_MARKERS = ["o", "s", "^", "D", "v"]


def plot_training_curves(curves, out):
    groups = [(128, "1/4 cache"), (64, "1/8 cache"), (32, "1/16 cache")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True, gridspec_kw={"wspace": 0.08})
    mha = curves.get("mha")
    for ax, (cache, title) in zip(axes, groups):
        models = [m for m in MODELS if m[3] == cache and m[0] in curves]
        if mha:
            ax.plot(mha["epoch"], mha["val"], color=INK_2, linewidth=1.2, linestyle=(0, (3, 3)),
                    label=f"MHA (full cache): {mha['val'][-1]:.3f}")
        tk = 0
        for key, label, fam, _ in models:
            c = curves[key]
            marker = "o"
            if fam == "tucker":
                marker = TUCKER_MARKERS[tk % len(TUCKER_MARKERS)]; tk += 1
            ax.plot(c["epoch"], c["val"], "-", marker=marker, color=FAMILY_COLOR[fam], linewidth=1.4,
                    markersize=4.5, markeredgecolor="white", markeredgewidth=0.6,
                    label=f"{label}: {c['val'][-1]:.3f}")
        ax.legend(loc="upper right", fontsize=6.3, frameon=False, handlelength=2.2, borderaxespad=0.2)
        ax.set_title(title, loc="left", fontsize=9, color=INK_2)
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_xlim(0.8, 5.2)
        ax.set_xlabel("Epoch")
        clean(ax, grid_axis="y")
    axes[0].set_ylabel("Validation loss (first 1000)")
    axes[0].set_ylim(3.25, 4.75)
    save(fig, out, "training_curves")


def plot_speedup_grid(dec, out):
    """heatmap: decode speedup over MHA for every (batch, context) setting"""
    settings = sorted({(b, c) for (k, b, c) in dec if k == "mha"})
    models = [m for m in MODELS if m[0] != "mha" and any((m[0], b, c) in dec for b, c in settings)]
    if not models:
        print("speedup_grid: no data")
        return
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    grid = np.full((len(models), len(settings)), np.nan)
    for i, (key, *_r) in enumerate(models):
        for j, (b, c) in enumerate(settings):
            if (key, b, c) in dec:
                grid[i, j] = dec[("mha", b, c)] / dec[(key, b, c)]
    cmap = LinearSegmentedColormap.from_list("div", ["#c2410c", "#f7f6f2", "#1d4ed8"])
    norm = TwoSlopeNorm(vmin=0.7, vcenter=1.0, vmax=2.0)
    fig, ax = plt.subplots(figsize=(7.2, 0.27 * len(models) + 1.2))
    ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto")
    for i in range(len(models)):
        for j in range(len(settings)):
            v = grid[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if (v > 1.6 or v < 0.78) else INK)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([m[1] for m in models])
    ax.set_xticks(range(len(settings)))
    ax.set_xticklabels([f"{c}" for b, c in settings], fontsize=7)
    # batch labels above the columns
    batches = sorted({b for b, _ in settings})
    for b in batches:
        cols = [j for j, (bb, _) in enumerate(settings) if bb == b]
        ax.text((cols[0] + cols[-1]) / 2, -0.85, f"batch {b}", ha="center", va="bottom", fontsize=8,
                color=INK_2, fontweight="bold")
        if cols[0] > 0:
            ax.axvline(cols[0] - 0.5, color="white", linewidth=3)
    # cache group separators
    last = None
    for i, m in enumerate(models):
        if last is not None and m[3] != last:
            ax.axhline(i - 0.5, color="white", linewidth=3)
        last = m[3]
    for i, m in enumerate(models):
        ax.get_yticklabels()[i].set_color(INK)
    ax.set_xlabel("Tokens of context")
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.025, pad=0.015)
    cb.set_label("Speedup over MHA (>1 is faster)", fontsize=7.5)
    cb.ax.tick_params(labelsize=7, length=0)
    cb.outline.set_visible(False)
    save(fig, out, "decode_speedup_grid")


def plot_train_throughput(train, out):
    models = [m for m in MODELS if (m[0], 1) in train or (m[0], 0) in train]
    if not models:
        print("train_throughput: no data")
        return
    ys, headers, height = rows_with_groups(models)
    fig, ax = plt.subplots(figsize=(4.6, 0.24 * height + 0.9))
    for key, label, fam, cache in models:
        c, y = FAMILY_COLOR[fam], ys[key]
        f, u = train.get((key, 1)), train.get((key, 0))
        if f and u:
            ax.plot([u, f], [y, y], color=GRID, linewidth=2, zorder=0)
        if u:
            ax.plot(u, y, "o", markersize=6.5, markerfacecolor="white", markeredgecolor=c, markeredgewidth=1.5)
        if f:
            ax.plot(f, y, "o", markersize=7, color=c, markeredgecolor="white", markeredgewidth=1)
            ax.text(f + 0.015, y, f"{f:.2f}", va="center", fontsize=7.5, color=INK_2)
    ax.axvline(1.0, color=INK_2, linewidth=0.8, linestyle=(0, (3, 3)), zorder=0)
    ax.set_xlabel("Training throughput relative to fused MHA (batch 32, length 256)")
    clean(ax)
    setup_rows(ax, models, ys, headers, height)
    hollow = Line2D([], [], marker="o", linestyle="", markersize=6.5, markerfacecolor="white",
                    markeredgecolor=INK_2, label="unfused")
    filled = Line2D([], [], marker="o", linestyle="", markersize=7, color=INK_2, label="fused kernels")
    family_legend(fig, [f for f in FAMILY_COLOR if any(m[2] == f for m in models)],
                  extra=[hollow, filled], ncol=3)
    save(fig, out, "train_throughput")


def plot_cache_layout(out):
    """schematic: what one token stores in the cache of one layer, drawn to scale"""
    from matplotlib.patches import Rectangle
    rows = [  # label, family, [(width, kind, text)]
        ("MHA", "sharing", [(32, "k", "")] * 8 + [(32, "v", "")] * 8),
        ("GQA (2 KV heads)", "sharing", [(32, "k", "")] * 2 + [(32, "v", "")] * 2),
        ("MQA", "sharing", [(32, "k", "K"), (32, "v", "V")]),
        ("Tucker (8,32,32)", "tucker", [(32, "k", "$XU_3$"), (32, "v", r"$X\tilde U_3$")]),
        ("MLA ($d_c$=64)", "mla", [(64, "kv", "$c$")]),
    ]
    fig, ax = plt.subplots(figsize=(6.8, 2.0))
    h = 0.62
    for i, (label, fam, blocks) in enumerate(rows):
        x, col = 0, FAMILY_COLOR[fam]
        for w, kind, txt in blocks:
            face = {"k": col, "v": col, "kv": col}[kind]
            alpha = {"k": 1.0, "v": 0.45, "kv": 0.75}[kind]
            ax.add_patch(Rectangle((x, i - h / 2), w, h, facecolor=face, alpha=alpha,
                                   edgecolor=SURFACE, linewidth=1.2,
                                   hatch="////" if kind == "kv" else None))
            if txt:
                ax.text(x + w / 2, i, txt, ha="center", va="center", fontsize=7,
                        color="white" if kind == "k" else INK)
            x += w
        floats = sum(w for w, *_ in blocks)
        ax.text(x + 6, i, f"{floats} floats" + ("" if floats == 512 else f"  (1/{512 // floats})")
                + ("; one latent used as keys and values" if fam == "mla" else ""),
                va="center", fontsize=7.5, color=INK_2)
    ax.text(128, -0.62, "keys (dark)", ha="center", fontsize=7, color=INK_2)
    ax.text(384, -0.62, "values (light)", ha="center", fontsize=7, color=INK_2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.9)
    ax.set_xlim(0, 600)
    ax.set_xticks([])
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    save(fig, out, "cache_layout")


def fit_decode(dec, batch=32):
    """least squares fit decode_ms = a + b * ctx per model at one batch size.
    a = fixed cost of a step, b = cost per cached token"""
    fits = {}
    for key, *_ in MODELS:
        pts = sorted((c, v) for (k, b, c), v in dec.items() if k == key and b == batch)
        if len(pts) < 2:
            continue
        n = len(pts)
        mx = sum(c for c, _ in pts) / n
        my = sum(v for _, v in pts) / n
        slope = sum((c - mx) * (v - my) for c, v in pts) / sum((c - mx) ** 2 for c, _ in pts)
        fits[key] = (my - slope * mx, slope)
    return fits


def load_profile(results_dir):
    """mean over rounds of every column of profile_decode.csv per (model, batch, ctx)"""
    acc = defaultdict(lambda: defaultdict(list))
    for path in glob.glob(os.path.join(results_dir, "profile_decode*.csv")):
        for r in csv.DictReader(open(path, newline="")):
            k = (model_key(r["attn"], r["attn_args"].split(";")), int(r["batch"]), int(r["ctx"]))
            for col, v in r.items():
                if col.endswith("_ms") or col.endswith("_n") or col == "n_ops":
                    acc[k][col].append(float(v))
    return {k: {c: sum(v) / len(v) for c, v in cols.items()} for k, cols in acc.items()}


def plot_step_breakdown(fits, prof, out, ctx=1024, batch=32):
    """decode step at (batch, ctx) split into the fixed cost and the part that grows with
    the cached context, from the fit over context lengths"""
    models = [m for m in MODELS if m[0] in fits]
    ys, headers, height = rows_with_groups(models)
    fig, ax = plt.subplots(figsize=(6.4, 0.25 * height + 0.9))
    for key, label, fam, cache in models:
        a, b = fits[key]
        y = ys[key]
        ax.barh(y, a, height=0.62, color="#c9c7c1", edgecolor=SURFACE, linewidth=1)
        ax.barh(y, b * ctx, left=a, height=0.62, color=FAMILY_COLOR[fam], edgecolor=SURFACE, linewidth=1)
        txt = f"{a + b * ctx:.0f} ms"
        p = prof.get((key, batch, ctx))
        if p:
            txt += f"  ({p['n_ops']:.0f} ops)"
        ax.text(a + b * ctx + 6, y, txt, va="center", fontsize=7.5, color=INK_2)
    mha_a = fits["mha"][0]
    ax.axvline(mha_a, color=INK_2, linestyle="--", linewidth=0.9)
    setup_rows(ax, models, ys, headers, height)
    ax.set_xlim(0, max(a + b * ctx for a, b in fits.values()) * 1.32)
    ax.set_xlabel(f"Time per decoding step (ms), batch {batch}, {ctx} tokens of context")
    clean(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color="#c9c7c1", label="fixed cost per step")]
    handles += [plt.Rectangle((0, 0), 1, 1, color=FAMILY_COLOR[f], label=f"grows with context: {FAMILY_LABEL[f].split(' (')[0]}")
                for f in ("sharing", "tucker", "mla")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, out, "decode_breakdown")


def write_profile_table(fits, prof, out, ctx=1024, batch=32):
    """LaTeX rows: ops per step and time per op type at (batch, ctx), plus the fit"""
    lines, last = [], None
    for key, label, fam, cache in MODELS:
        p = prof.get((key, batch, ctx))
        if not p or key not in fits:
            continue
        if last is not None and cache != last:
            lines.append(r"\midrule")
        last = cache
        name = re.sub(r"d_c=(\d+)", r"$d_c{=}\1$", label).replace("GQA (2 KV heads)", r"GQA ($n_{kv}{=}2$)")
        a, b = fits[key]
        lines.append(f"{name} & {p['n_ops']:.0f} & {p['step_ms']:.0f} & {p['matmul_ms']:.0f} & "
                     f"{p['elementwise_ms']:.0f} & {p['layout_ms']:.0f} & {p['kv cache_ms']:.0f} & "
                     f"{a:.0f} & {b * 1000:.0f} \\\\")
    with open(os.path.join(out, "table_profile_rows.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def write_tables(runs, curves, dec, noc, out):
    """LaTeX rows for the report's quality table and decode table"""
    lines = []
    last = None
    for key, label, fam, cache in MODELS:
        if key not in runs:
            continue
        if last is not None and cache != last:
            lines.append(r"\midrule")
        last = cache
        r, c = runs[key], curves.get(key, {})
        name = re.sub(r"d_c=(\d+)", r"$d_c{=}\1$", label).replace("GQA (2 KV heads)", r"GQA ($n_{kv}{=}2$)")
        lo, hi = r["ci"]
        params = f"{r['params']:,}".replace(",", "{,}")
        lines.append(f"{name} & {cache} & {params} & {c.get('val1000', float('nan')):.3f} & "
                     f"{c.get('bleu100', float('nan')):.2f} & {r['val_loss']:.3f} & "
                     f"{r['bleu']:.2f} [{lo:.1f}, {hi:.1f}] \\\\")
    with open(os.path.join(out, "table_quality_rows.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    # decode: ms per token at a few settings + speedup at (32, 1024)
    cols = [(1, 1024), (8, 2048), (16, 1024), (32, 1024)]
    lines = []
    last = None
    for key, label, fam, cache in MODELS:
        if not any((key, b, c) in dec for b, c in cols):
            continue
        if last is not None and cache != last:
            lines.append(r"\midrule")
        last = cache
        name = re.sub(r"d_c=(\d+)", r"$d_c{=}\1$", label).replace("GQA (2 KV heads)", r"GQA ($n_{kv}{=}2$)")
        cells = [f"{dec[(key, b, c)]:.0f}" if (key, b, c) in dec else "--" for b, c in cols]
        nc = noc.get((key, 8, 2048))
        kv = f"{nc / dec[(key, 8, 2048)]:.0f}$\\times$" if nc and (key, 8, 2048) in dec else "--"
        sp = (f"{dec[('mha', 32, 1024)] / dec[(key, 32, 1024)]:.2f}$\\times$"
              if (key, 32, 1024) in dec and ("mha", 32, 1024) in dec else "--")
        lines.append(f"{name} & " + " & ".join(cells) + f" & {sp} & {kv} \\\\")
    with open(os.path.join(out, "table_decode_rows.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote tables to", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--results", default="results/final_DESKTOP-DG7FKK5")
    p.add_argument("--out", default="figures/summary")
    p.add_argument("--train", default=None,
                   help="results dir for the e2 training benchmark (default: same as --results)")
    p.add_argument("--profile", default=None, help="results dir with profile_decode.csv")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = load_runs(a.runs)
    dec, noc = load_decode(a.results)
    print("models with quality results:", sorted(runs))
    plot_quality(runs, a.out)
    plot_cache_memory(a.out)
    plot_decode_speedup(dec, a.out)
    plot_kv_cache_effect(dec, noc, a.out)
    plot_cache_layout(a.out)
    curves = load_curves(a.runs)
    plot_training_curves(curves, a.out)
    plot_speedup_grid(dec, a.out)
    plot_train_throughput(relative_train(load_train(a.train or a.results)), a.out)
    write_tables(runs, curves, dec, noc, a.out)
    fits = fit_decode(dec)
    prof = load_profile(a.profile) if a.profile else {}
    plot_step_breakdown(fits, prof, a.out)
    write_profile_table(fits, prof, a.out)


if __name__ == "__main__":
    main()
