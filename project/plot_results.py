"""
Make the report figures from the benchmark CSVs.

  python -m project.plot_results                       # all results/e1_*.csv, e2_*.csv
  python -m project.plot_results --gpu "RTX 5070"      # only rows whose gpu contains this
  python -m project.plot_results --out figures/aws
  python -m project.plot_results --results results/final_<host> --out figures/final

Figures (see docs/experiment_plan.md):
  fig1_decode_latency   decode ms/token vs context, one panel per batch size
  fig2_cache_size       KV cache MB vs context: measured (markers) vs theory (dashed)
  fig3_cache_speedup    no-cache / cache time per token vs context
  fig4_quality_vs_cache val loss and BLEU vs KV cache size (from runs/*/summary.json)
  fig5_train_throughput training tokens/s vs sequence length
  table_quality.{md,tex} the E3 table: cache, attention params, val loss, ppl, BLEU

Every variant keeps the same color + marker in every figure.
"""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from project.theory import variants  # noqa: E402

# each variant always gets the same color and marker
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
VARIANT_ORDER = [
    "MHA", "GQA (n_kv=4)", "GQA (n_kv=2)", "MQA",
    "Tucker (8,64,64)", "Tucker (8,32,32)", "Tucker (8,16,16)", "Tucker (4,32,32)",
]
# GQA (n_kv=4) is never run, so (8,128,32) (same cache and ~same attn params as MQA) takes its color
COLOR_SLOT = {name: i for i, name in enumerate(VARIANT_ORDER)}
COLOR_SLOT["Tucker (8,128,32)"] = 1
VARIANT_ORDER.insert(VARIANT_ORDER.index("Tucker (4,32,32)") + 1, "Tucker (8,128,32)")
INK, INK_MUTED, GRID = "#1f1f1e", "#5f5e5a", "#e4e3df"


def style(name):
    if name in COLOR_SLOT:
        i = COLOR_SLOT[name]
        return {"color": PALETTE[i], "marker": MARKERS[i]}
    return {"color": "#8a8985", "marker": "o"}  # unknown variants: neutral gray


def variant_name(row):
    """Readable variant name from attn + attn_args, matching project/theory.py names."""
    attn = row["attn"].lower()
    args = dict(a.split("=", 1) for a in row.get("attn_args", "").split(";") if "=" in a)
    if attn == "mha":
        return "MHA"
    if attn == "mqa":
        return "MQA"
    if attn == "gqa":
        return f"GQA (n_kv={args.get('n_kv', '?')})"
    if attn == "tucker":
        return f"Tucker ({args.get('ranks', '?')})"
    return row["attn"]


def load(pattern, gpu_filter):
    rows = []
    for path in sorted(glob.glob(pattern)):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if gpu_filter and gpu_filter.lower() not in r.get("gpu", "").lower():
                    continue
                r["variant"] = variant_name(r)
                rows.append(r)
    return rows


def ordered(names):
    known = [v for v in VARIANT_ORDER if v in names]
    return known + sorted(n for n in names if n not in VARIANT_ORDER)


_PLAIN = FuncFormatter(lambda v, _: f"{v:g}")


def setup_axes(ax, xlabel, ylabel, logx=True):
    if logx:
        ax.set_xscale("log", base=2)
        # ticks exactly at the measured sizes (64, 256, 1000, 40, ...)
        xs = sorted({float(x) for ln in ax.get_lines() for x in ln.get_xdata()})
        if xs:
            ax.set_xticks(xs)
        ax.minorticks_off()
        ax.xaxis.set_major_formatter(_PLAIN)
    if ax.get_yscale() == "log":
        ax.yaxis.set_major_formatter(_PLAIN)
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_MUTED)
    ax.tick_params(colors=INK_MUTED, labelcolor=INK)


def line(ax, xs, ys, name, **kw):
    """One line per variant; repeated measurements at the same x (rounds) are averaged."""
    s = style(name)
    by_x = defaultdict(list)
    for x, y in zip(xs, ys):
        by_x[x].append(y)
    pts = sorted((x, sum(v) / len(v)) for x, v in by_x.items())
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=s["color"], marker=s["marker"],
            linewidth=2, markersize=6, markeredgecolor="white", markeredgewidth=1, label=name, **kw)


def legend(fig, axes):
    handles, labels = {}, {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    names = ordered(list(handles))
    # put the legend above the figure so it never covers the subplot titles
    # (wide figures get everything in one row)
    ncol = len(names) if fig.get_figwidth() >= 10 else min(4, len(names))
    fig.legend([handles[n] for n in names], names, loc="lower center", ncol=ncol,
               frameon=False, bbox_to_anchor=(0.5, 1.0), labelcolor=INK)


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(out, name + ".{pdf,png}"))


def group(rows, *keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    return g


# ---------------------------------------------------------------------------


def fig_decode_latency(rows, out, fused):
    rows = [r for r in rows if r["fused"] == str(int(fused))]
    if not rows:
        return
    batches = sorted({int(r["batch"]) for r in rows})
    fig, axes = plt.subplots(1, len(batches), figsize=(4.2 * len(batches), 3.4), squeeze=False, sharey=True)
    axes = axes[0]
    for ax, b in zip(axes, batches):
        sub = [r for r in rows if int(r["batch"]) == b]
        for (name,), rs in group(sub, "variant").items():
            line(ax, [int(r["ctx"]) for r in rs], [float(r["decode_ms"]) for r in rs], name)
        setup_axes(ax, "context length (tokens)", "decode time (ms / token)" if b == batches[0] else "")
        ax.set_title(f"batch {b}", color=INK, fontsize=10)
    # shared y axis: set the range once, after every panel has its data
    axes[0].set_ylim(0, max(float(r["decode_ms"]) for r in rows) * 1.08)
    legend(fig, axes)
    save(fig, out, f"fig1_decode_latency{'_fused' if fused else ''}")


def fig_cache_size(rows, out):
    rows = [r for r in rows if r["batch"] == "1" and r["fused"] == "0"]
    if not rows:
        return
    n_embd, n_head = int(rows[0]["n_embd"]), int(rows[0]["n_head"])
    theory = {v.name: v.cache_floats for v in variants(n_embd, n_head)}
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for (name,), rs in group(rows, "variant").items():
        ctxs = sorted(int(r["ctx"]) for r in rs)
        line(ax, ctxs, [float(r["cache_mb"]) for r in sorted(rs, key=lambda r: int(r["ctx"]))], name,
             linestyle="none")
        if name in theory:  # 4 layers, fp32, batch 1
            ax.plot(ctxs, [theory[name] * 4 * 4 * c / 1e6 for c in ctxs], color=style(name)["color"],
                    linewidth=1.2, linestyle="--")
    ax.set_yscale("log", base=2)
    setup_axes(ax, "context length (tokens)", "KV cache, batch 1 (MB)")
    ax.text(0.02, 0.97, "markers: measured   dashed: theory", transform=ax.transAxes, va="top",
            color=INK_MUTED, fontsize=8)
    legend(fig, [ax])
    save(fig, out, "fig2_cache_size")


def fig_cache_speedup(rows, out):
    rows = [r for r in rows if r["fused"] == "0" and r.get("cache_speedup")]
    if not rows:
        return
    batches = sorted({int(r["batch"]) for r in rows})
    fig, axes = plt.subplots(1, len(batches), figsize=(4.2 * len(batches), 3.4), squeeze=False)
    axes = axes[0]
    for ax, b in zip(axes, batches):
        sub = [r for r in rows if int(r["batch"]) == b]
        for (name,), rs in group(sub, "variant").items():
            line(ax, [int(r["ctx"]) for r in rs], [float(r["cache_speedup"]) for r in rs], name)
        setup_axes(ax, "context length (tokens)", "speedup from KV cache (x)")
        ax.set_title(f"batch {b}", color=INK, fontsize=10)
        ax.set_ylim(bottom=0)
    legend(fig, axes)
    save(fig, out, "fig3_cache_speedup")


def fig_train_throughput(rows, out):
    if not rows:
        return
    fused_modes = sorted({r["fused"] for r in rows})
    fig, axes = plt.subplots(1, len(fused_modes), figsize=(4.2 * len(fused_modes), 3.4), squeeze=False,
                             sharey=True)
    axes = axes[0]
    for ax, fz in zip(axes, fused_modes):
        sub = [r for r in rows if r["fused"] == fz]
        for (name,), rs in group(sub, "variant").items():
            line(ax, [int(r["seq"]) for r in rs], [float(r["tokens_per_s"]) for r in rs], name)
        setup_axes(ax, "sequence length (tokens)", "training throughput (tokens / s)" if ax is axes[0] else "")
        ax.set_title("fused kernels" if fz == "1" else "no fused kernels", color=INK, fontsize=10)
    axes[0].set_ylim(0, max(float(r["tokens_per_s"]) for r in rows) * 1.08)
    legend(fig, axes)
    save(fig, out, "fig5_train_throughput")


def load_runs(runs_dir, lr, epochs, allow_short=False, eval_n=500):
    """Finished E3 runs (have a BLEU score) with the given lr and number of epochs."""
    out = []
    for path in sorted(glob.glob(os.path.join(runs_dir, "*", "summary.json"))):
        with open(path) as f:
            s = json.load(f)
        a = s["args"]
        if "bleu" not in s or (a.get("max_steps") and not allow_short) or abs(a["lr"] - lr) > 1e-12 or s.get("epochs_done") != epochs:
            continue
        s["variant"] = variant_name({"attn": a["attn"], "attn_args": ";".join(a.get("attn_arg") or [])})
        s["cache"] = s["cache_floats_per_token_per_layer"]
        ev = os.path.join(os.path.dirname(path), f"eval_test{eval_n}.json")
        if os.path.exists(ev):  # bigger eval from project/eval_iwslt.py
            with open(ev) as f:
                s["eval"] = json.load(f)
        out.append(s)
    names = [s["variant"] for s in out]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        print("warning: more than one run for", ", ".join(sorted(dup)), "- using the latest one")
        latest = {}
        for s in sorted(out, key=lambda s: s["env"]["timestamp"]):
            latest[s["variant"]] = s
        out = list(latest.values())
    return sorted(out, key=lambda s: ordered([x["variant"] for x in out]).index(s["variant"]))


def fig_quality_vs_cache(runs, out):
    if not runs:
        return
    # use the bigger eval (eval_iwslt.py) when every run has it
    big = all("eval" in s for s in runs)
    if big:
        e = runs[0]["eval"]
        panels = ((lambda s: s["eval"]["val_loss"], None, f"validation loss ({e['val_sentences']} sentences)"),
                  (lambda s: s["eval"]["bleu"], lambda s: s["eval"]["bleu_ci95"],
                   f"BLEU ({e['test_sentences']} test sentences, 95% CI)"))
    else:
        panels = ((lambda s: s["final_val_loss"], None, "validation loss"),
                  (lambda s: s["bleu"], None, "BLEU (100 test sentences)"))
    # several variants share a cache size (e.g. 4 at 64): spread them a bit sideways so the
    # error bars don't sit on top of each other. ticks stay at the real cache sizes.
    same_cache = {}
    for s in sorted(runs, key=lambda s: ordered([r["variant"] for r in runs]).index(s["variant"])):
        same_cache.setdefault(s["cache"], []).append(s["variant"])

    def dodged(s):
        group_ = same_cache[s["cache"]]
        k = group_.index(s["variant"]) - (len(group_) - 1) / 2
        return s["cache"] * 2 ** (0.07 * k)

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for ax, (get_y, get_ci, ylabel) in zip(axes, panels):
        for s in runs:
            st = style(s["variant"])
            y = get_y(s)
            yerr = None
            if get_ci:
                lo, hi = get_ci(s)
                yerr = [[y - lo], [hi - y]]
            ax.errorbar([dodged(s)], [y], yerr=yerr, linestyle="none", marker=st["marker"], color=st["color"],
                        markersize=8, markeredgecolor="white", markeredgewidth=1, elinewidth=1.5, capsize=3,
                        label=s["variant"])
        setup_axes(ax, "KV cache (floats / token / layer)", ylabel)
        ax.set_xticks(sorted(same_cache))
    legend(fig, axes)
    save(fig, out, "fig4_quality_vs_cache")


def table_quality(runs, out):
    if not runs:
        return
    os.makedirs(out, exist_ok=True)
    mha = next((s for s in runs if s["variant"] == "MHA"), None)
    has_eval = all("eval" in s for s in runs)
    n = runs[0]["eval"]["test_sentences"] if has_eval else 0
    md = ["| variant | cache | cache vs MHA | attn params / layer | val loss | val ppl | BLEU |"
          + (f" val loss (all {runs[0]['eval']['val_sentences']}) | BLEU ({n}) [95% CI] |" if has_eval else ""),
          "|---|---:|---:|---:|---:|---:|---:|" + ("---:|---:|" if has_eval else "")]
    tex = []
    for s in runs:
        per_layer = s["params_attn"] // 4  # 4 layers; includes biases, unlike project/theory.py
        rel = f"{s['cache'] / mha['cache']:.3f}" if mha else ""
        md.append(f"| {s['variant']} | {s['cache']} | {rel} | {per_layer:,} | {s['final_val_loss']:.3f} "
                  f"| {s['final_val_ppl']:.2f} | {s['bleu']:.2f} |"
                  + (f" {s['eval']['val_loss']:.3f} | {s['eval']['bleu']:.2f} [{s['eval']['bleu_ci95'][0]:.1f}, "
                     f"{s['eval']['bleu_ci95'][1]:.1f}] |" if has_eval else ""))
        # rows for the report's Table (tab:quality), without the "cache vs MHA" column
        tex.append(f"{s['variant']} & {s['cache']} & {per_layer:,} & {s['final_val_loss']:.3f} "
                   f"& {s['final_val_ppl']:.2f} & {s['bleu']:.2f}"
                   + (f" & {s['eval']['val_loss']:.3f} & {s['eval']['bleu']:.2f}" if has_eval else "") + " \\\\")
    for ext, lines in (("md", md), ("tex", tex)):
        with open(os.path.join(out, f"table_quality.{ext}"), "w") as f:
            f.write("\n".join(lines) + "\n")
    print("\n".join(md))
    print("wrote", os.path.join(out, "table_quality.{md,tex}"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--gpu", default=None, help="keep rows whose gpu column contains this")
    p.add_argument("--out", default="figures")
    p.add_argument("--runs", default="runs", help="E3 run folders (summary.json)")
    p.add_argument("--lr", type=float, default=0.002, help="only E3 runs with this lr")
    p.add_argument("--epochs", type=int, default=5, help="only E3 runs with this many epochs")
    p.add_argument("--eval-n", type=int, default=500, help="use runs/*/eval_test<N>.json if there")
    p.add_argument("--allow-short", action="store_true", help="also use runs capped with --max-steps (smoke tests)")
    a = p.parse_args()

    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
    dec = load(os.path.join(a.results, "e1_*.csv"), a.gpu)
    trn = load(os.path.join(a.results, "e2_*.csv"), a.gpu)
    print(f"{len(dec)} decode rows, {len(trn)} train rows")
    fig_decode_latency(dec, a.out, fused=False)
    fig_decode_latency(dec, a.out, fused=True)
    fig_cache_size(dec, a.out)
    fig_cache_speedup(dec, a.out)
    fig_train_throughput(trn, a.out)
    runs = load_runs(a.runs, a.lr, a.epochs, a.allow_short, a.eval_n)
    print(f"{len(runs)} finished E3 runs")
    fig_quality_vs_cache(runs, a.out)
    table_quality(runs, a.out)


if __name__ == "__main__":
    main()
