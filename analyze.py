"""Summarize runs: one row per (order, segment, balance) over seeds, plus figures.

    python analyze.py runs            # writes runs/summary.md and runs/fig_*.png

Metrics
  val loss            mean over topics on the common val set, final and mean of last 3 evals
  topic spread        std over topics of final val loss (does order leave some topics behind?)
  forgetting          blocked: val loss of a topic vs steps since it was last trained
  in-segment shape    blocked: detrended train loss by position in the segment
                      (how fast the model adapts to the topic it is on)
  MaxVio              after warmup; blocked also at the first step of a segment vs the rest
  topic-expert MI     mutual information between topic and chosen expert on val, / log E
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_run(d: Path):
    cfg = json.load(open(d / "config.json"))
    steps = [json.loads(l) for l in open(d / "steps.jsonl")]
    evals = [json.loads(l) for l in open(d / "eval.jsonl")]
    return cfg, steps, evals


def mutual_info(load) -> float:
    """MI(topic; expert) / log E from a [T, E] count matrix."""
    p = np.asarray(load, dtype=float)
    p = p / p.sum()
    pt, pe = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log(p[nz] / (pt @ pe)[nz])).sum() / np.log(p.shape[1]))


def last_seen(step_topic: np.ndarray, T: int, at_step: int):
    """Steps since each topic was last trained, as of at_step (1-based)."""
    out = np.full(T, np.nan)
    for t in range(T):
        hits = np.flatnonzero(step_topic[:at_step] == t)
        if len(hits):
            out[t] = at_step - (hits[-1] + 1)
    return out


def topics_per_step(key):
    """1 for blocked (any segment length), m for mix, None otherwise."""
    order, param, _ = key
    return 1 if order == "blocked" else param if order == "mix" else None


def gap_tables(groups) -> list:
    """Gaps to shuffle with the same variant, paired by seed (same init and same data seed).

    Pairing removes the init noise both runs share, so it resolves smaller gaps than
    comparing group means. Also: per-topic gaps, to see whether a gap is spread over
    all topics or comes from a few.
    """
    def by_seed(runs):
        return {(cfg["seed"], cfg.get("data_seed")): ev[-1] for _, cfg, _, ev in runs}

    lines = ["\n## Gap to shuffle (same variant), paired by seed\n",
             "| order | segment / topics per step | balance | pairs | gap (mean ± sd over pairs) | "
             "topics worse | per-topic gap min / median / max |", "|" + " --- |" * 7]
    for key, runs in sorted(groups.items()):
        order, param, variant = key
        base = groups.get(("shuffle", 0, variant))
        if order == "shuffle" or not base:
            continue
        a, b = by_seed(runs), by_seed(base)
        seeds = sorted(set(a) & set(b))
        if not seeds:
            continue
        gaps = [a[s]["val_loss"] - b[s]["val_loss"] for s in seeds]
        per_topic = np.mean([np.subtract(a[s]["val_loss_topic"], b[s]["val_loss_topic"]) for s in seeds], axis=0)
        sd = f" ± {np.std(gaps, ddof=1):.4f}" if len(gaps) > 1 else ""
        lines.append(f"| {order} | {param or '–'} | {variant} | {len(seeds)} | {np.mean(gaps):+.4f}{sd} | "
                     f"{int((per_topic > 0).sum())} / {len(per_topic)} | {per_topic.min():+.3f} / "
                     f"{np.median(per_topic):+.3f} / {per_topic.max():+.3f} |")
    return lines


def main(root: str) -> None:
    root = Path(root)
    groups = defaultdict(list)
    for d in sorted(p for p in root.iterdir() if (p / "done").exists()):
        cfg, steps, evals = load_run(d)
        variant = "dense" if cfg.get("dense") else cfg["balance"] + (
            f"-w{cfg['qb_window']}" if cfg.get("qb_window", 1) > 1 else "")
        if cfg.get("beta1", 0.9) != 0.9:
            variant += f"-b1={cfg['beta1']}"
        param = {"blocked": cfg["segment_steps"], "mix": cfg.get("mix_topics", 0)}.get(cfg["order"], 0)
        key = (cfg["order"], param, variant)
        groups[key].append((d.name, cfg, steps, evals))
    if not groups:
        raise SystemExit(f"no finished runs in {root}")

    rows, forget, inseg, curves = [], defaultdict(list), defaultdict(list), {}
    mv_by_pos = defaultdict(list)
    for key, runs in sorted(groups.items()):
        order, seg, bal = key
        r = defaultdict(list)
        for name, cfg, steps, evals in runs:
            warm = cfg["warmup"]
            T = cfg["data_meta"]["num_topics"]
            final = evals[-1]
            r["final"].append(final["val_loss"])
            r["last3"].append(np.mean([e["val_loss"] for e in evals[-3:]]))
            r["spread"].append(float(np.std(final["val_loss_topic"])))
            mv = np.array([np.mean(s["maxvio"]) if s["maxvio"] else np.nan for s in steps])
            r["maxvio"].append(mv[warm:].mean())
            r["mi"].append(np.mean([mutual_info(l) for l in final["load"]]) if final["load"] else np.nan)
            if order == "blocked":
                pos = np.array([s["pos"] for s in steps])
                after = np.arange(len(steps)) >= warm
                r["mv_switch"].append(mv[after & (pos == 0)].mean())
                mv_by_pos[key].append([mv[after & (pos == p)].mean() for p in range(seg)])
                if (after & (pos > 0)).any():
                    r["mv_rest"].append(mv[after & (pos > 0)].mean())
                st = np.array([s["topic"] for s in steps])
                for e in evals[1:]:  # forgetting: relative val loss vs steps since last seen
                    gap = last_seen(st, T, e["step"])
                    rel = np.array(e["val_loss_topic"]) - e["val_loss"]
                    forget[key] += list(zip(gap, rel))
                # Train loss minus its moving average over one round (T segments): removes
                # overall progress and the mean topic difficulty, leaves the within-segment shape.
                loss = np.array([s["loss"] for s in steps])
                w = T * seg
                trend = np.convolve(loss, np.ones(w) / w, mode="same")
                detr = loss - trend
                seg_start = np.flatnonzero(pos == 0)
                for s0 in seg_start[(seg_start >= warm + w) & (seg_start + seg <= len(loss) - w)]:
                    if seg > 1:
                        inseg[key].append(detr[s0 : s0 + seg])
            curves.setdefault(key, []).append(([e["step"] for e in evals], [e["val_loss"] for e in evals]))
        rows.append((key, len(runs), r))

    def fmt(v):
        m = np.mean(v)
        return "–" if np.isnan(m) else f"{m:.3f}"

    def ms(v):
        return f"{np.mean(v):.4f} ± {np.std(v):.4f}" if len(v) > 1 else f"{np.mean(v):.4f}"

    lines = ["| order | segment / topics per step | balance | seeds | final val loss | last-3 val loss | topic spread | "
             "MaxVio | MaxVio switch / rest | topic-expert MI |", "|" + " --- |" * 10]
    for (order, seg, bal), n, r in rows:
        sw = (f"{np.mean(r['mv_switch']):.3f} / {np.mean(r['mv_rest']):.3f}"
              if r["mv_switch"] and r["mv_rest"] and not np.isnan(np.mean(r["mv_switch"])) else "–")
        lines.append(f"| {order} | {seg or '–'} | {bal} | {n} | {ms(r['final'])} | {ms(r['last3'])} | "
                     f"{np.mean(r['spread']):.4f} | {fmt(r['maxvio'])} | {sw} | {fmt(r['mi'])} |")
    for key, pts in forget.items():
        pts = np.array([p for p in pts if not np.isnan(p[0])])
        if len(pts) > 2:
            c = np.corrcoef(pts[:, 0], pts[:, 1])[0, 1]
            lines.append(f"\nforgetting {key}: corr(steps since seen, relative topic loss) = {c:+.3f}")
    for key, segs in inseg.items():
        m = np.mean(segs, axis=0)
        lines.append(f"in-segment train loss {key} (detrended), first -> last step of a segment: "
                     f"{m[0]:+.4f} -> {m[-1]:+.4f}")
    for key in inseg:
        loss_p = np.mean(inseg[key], axis=0)
        mv_p = np.mean(mv_by_pos[key], axis=0)
        lines.append(f"\nby position in segment {key}\n\n| pos | detrended train loss | MaxVio |\n| --- | --- | --- |")
        lines += [f"| {p} | {loss_p[p]:+.4f} | {mv_p[p]:.3f} |" for p in range(len(loss_p))]
    lines += gap_tables(groups)
    (root / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipped figures")
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for key, runs in curves.items():
        for i, (x, y) in enumerate(runs):
            ax.plot(x, y, color=f"C{list(curves).index(key)}", alpha=0.8, label=str(key) if i == 0 else None)
    ax.set(xlabel="step", ylabel="val loss (mean over topics)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(root / "fig_val_loss.png", dpi=150)
    if forget:
        fig, ax = plt.subplots(figsize=(6, 4))
        for i, (key, pts) in enumerate(forget.items()):
            pts = np.array([p for p in pts if not np.isnan(p[0])])
            if not len(pts):
                continue
            bins = np.unique(np.quantile(pts[:, 0], np.linspace(0, 1, 11)))
            which = np.clip(np.digitize(pts[:, 0], bins) - 1, 0, len(bins) - 2)
            xs = [pts[which == b, 0].mean() for b in range(len(bins) - 1) if (which == b).any()]
            ys = [pts[which == b, 1].mean() for b in range(len(bins) - 1) if (which == b).any()]
            ax.plot(xs, ys, "o-", color=f"C{i}", label=str(key))
        ax.axhline(0, color="gray", lw=0.5)
        ax.set(xlabel="steps since the topic was last trained", ylabel="topic val loss − mean val loss")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(root / "fig_forgetting.png", dpi=150)
    pts = defaultdict(list)
    for key, runs in groups.items():
        m = topics_per_step(key)
        base = groups.get(("shuffle", 0, key[2]))
        if m is None or not base or (key[0] == "blocked" and key[1] != 1):
            continue
        b = {cfg["seed"]: ev[-1]["val_loss"] for _, cfg, _, ev in base}
        gaps = [ev[-1]["val_loss"] - b[cfg["seed"]] for _, cfg, _, ev in runs if cfg["seed"] in b]
        if gaps:
            pts[key[2]].append((m, np.mean(gaps), np.std(gaps)))
    if pts:
        fig, ax = plt.subplots(figsize=(5, 3.6))
        for i, (variant, xs) in enumerate(sorted(pts.items())):
            xs = sorted(xs)
            ax.errorbar([x[0] for x in xs], [x[1] for x in xs], yerr=[x[2] for x in xs],
                        fmt="o-", color=f"C{i}", capsize=3, label=variant)
        ax.axhline(0, color="gray", lw=0.8, ls="--", label="shuffle")
        ax.set_xscale("log", base=2)
        ax.set(xlabel="topics per step", ylabel="final val loss − shuffle (paired by seed)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(root / "fig_topics_per_step.png", dpi=150)
    print(f"wrote {root / 'summary.md'} and figures")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs")
