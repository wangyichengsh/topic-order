"""Train one run: a data order x a balancing rule x a seed.

    python train.py --data data/streams --order shuffle --balance qb --seed 1 --out runs/shuffle_qb_s1
    python train.py --data data/streams --order blocked --segment-steps 20 --balance qb --seed 1 \
        --out runs/blocked20_qb_s1

Every order is a permutation of the same training sequences (checked at start-up),
so runs differ only in which sequences share a step and in what order steps come.
  shuffle   sequences permuted at random; each step mixes topics
  mix       every step holds exactly --mix-topics topics in equal shares (see make_mix_order)
  blocked   each topic's sequences cut into segments of --segment-steps steps; rounds
            of one segment per topic in random order, never the same topic twice in
            a row; every step holds one topic

Writes steps.jsonl (per step), eval.jsonl (every --eval-every steps) and order.npy.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from balance import Balancer
from model import Config, Transformer, _ce_sum, chunked_cross_entropy, count_params, smoke_config


def make_order(topic: np.ndarray, seqs_per_step: int, kind: str, segment_steps: int, rng, mix_topics: int = 0):
    """Return (order [steps, seqs_per_step], step_topic [steps], pos_in_segment [steps])."""
    n = len(topic)
    steps = n // seqs_per_step
    if kind == "shuffle":
        order = rng.permutation(n).reshape(steps, seqs_per_step)
        return order, np.full(steps, -1), np.full(steps, -1)
    if kind == "mix":
        return make_mix_order(topic, seqs_per_step, mix_topics, rng)
    seg = segment_steps * seqs_per_step
    segments = {}
    for t in np.unique(topic):
        idx = rng.permutation(np.flatnonzero(topic == t))
        assert len(idx) % seg == 0, "rebuild data with this segment length in --segment-steps"
        segments[int(t)] = list(idx.reshape(-1, seg))
    seq, last = [], None
    while any(segments.values()):
        live = [t for t in segments if segments[t]]
        perm = list(rng.permutation(live))
        if len(perm) > 1 and perm[0] == last:  # avoid two segments of one topic back to back
            j = int(rng.integers(1, len(perm)))
            perm[0], perm[j] = perm[j], perm[0]
        for t in perm:
            seq.append((t, segments[t].pop(0)))
        last = perm[-1]
    order = np.concatenate([s for _, s in seq]).reshape(steps, seqs_per_step)
    step_topic = np.repeat([t for t, _ in seq], segment_steps)
    pos = np.tile(np.arange(segment_steps), len(seq))
    return order, step_topic, pos


def make_mix_order(topic: np.ndarray, seqs_per_step: int, m: int, rng):
    """Every step holds exactly m topics, seqs_per_step / m sequences of each.

    Each topic's sequences are cut into chunks of seqs_per_step / m. One round takes a
    random permutation of the T topics, splits it into T / m groups of m, and makes
    one step per group from one chunk of each topic. Every round uses one chunk per
    topic, so all sequences are used and topics stay evenly spread over training.
    m = T gives a stratified batch (every topic, equal shares) in each step.
    """
    topics = np.unique(topic)
    T = len(topics)
    assert m >= 1 and T % m == 0 and seqs_per_step % m == 0, \
        f"--mix-topics must divide both the topic count ({T}) and seqs per step ({seqs_per_step})"
    c = seqs_per_step // m
    chunks = {int(t): list(rng.permutation(np.flatnonzero(topic == t)).reshape(-1, c)) for t in topics}
    rounds = len(chunks[int(topics[0])])
    assert all(len(v) == rounds for v in chunks.values()), "topics must have equal sizes"
    rows = []
    for _ in range(rounds):
        perm = rng.permutation(topics)
        for g in range(T // m):
            rows.append(np.concatenate([chunks[int(t)].pop() for t in perm[g * m : (g + 1) * m]]))
    order = np.stack(rows)
    steps = len(order)
    return order, np.full(steps, -1), np.full(steps, -1)


def _mean(xs):
    return float(np.mean(xs)) if len(xs) else 0.0


def lr_at(step, steps, args):
    """Warmup, constant, then cosine decay over the last decay_frac of training (as in torchtitan)."""
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    decay_start = int(steps * (1 - args.decay_frac))
    if step < decay_start:
        return args.lr
    prog = (step - decay_start) / max(1, steps - decay_start)
    return args.lr * (args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * prog)))


@torch.no_grad()
def evaluate(model, val, val_topic, num_topics, micro_bs, device, amp, ce_fn):
    """Mean loss per topic, and per-layer expert load per topic [layers, T, E]."""
    model.eval()
    moe = model.moe_layers()
    n_exp = moe[0].E if moe else 0
    saved = [m.collect_margins for m in moe]
    for m in moe:
        m.collect_margins = False
    loss_sum = torch.zeros(num_topics, device=device)
    tok_sum = torch.zeros(num_topics, device=device)
    load = torch.zeros(len(moe), num_topics, n_exp, dtype=torch.long, device=device)
    for t in range(num_topics):
        rows = np.flatnonzero(val_topic == t)
        for i in range(0, len(rows), micro_bs):
            batch = torch.from_numpy(val[rows[i : i + micro_bs]].astype(np.int64)).to(device)
            x, y = batch[:, :-1], batch[:, 1:]
            with amp():
                h, stats = model.hidden(x)
                loss_sum[t] += chunked_cross_entropy(h, model.head.weight, y, ce_fn=ce_fn) * y.numel()
            tok_sum[t] += y.numel()
            for li, (counts, _) in enumerate(stats):
                load[li, t] += counts
    for m, c in zip(moe, saved):
        m.collect_margins = c
    model.train()
    return (loss_sum / tok_sum).tolist(), load.tolist()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/streams")
    p.add_argument("--out", required=True)
    p.add_argument("--order", choices=["shuffle", "blocked", "mix"], required=True)
    p.add_argument("--mix-topics", type=int, default=4, help="mix: topics per step, each with an equal share")
    p.add_argument("--segment-steps", type=int, default=20)
    p.add_argument("--balance", choices=["qb", "sign", "none"], default="qb")
    p.add_argument("--qb-window", type=int, default=1, help="QB bias = mean of the last W step estimates")
    p.add_argument("--dense", action="store_true", help="control: dense FFN with the same active size, no router")
    p.add_argument("--seed", type=int, default=1, help="model init")
    p.add_argument("--data-seed", type=int, default=None, help="data order (default: same as --seed)")
    p.add_argument("--steps", type=int, default=0, help="stop early (0: one pass over the data)")
    p.add_argument("--micro-bs", type=int, default=16, help="sequences per microbatch (8 if out of memory)")
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--decay-frac", type=float, default=0.2)
    p.add_argument("--min-lr-frac", type=float, default=0.1)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9, help="Adam momentum; 0.98 averages ~50 steps")
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--smoke", action="store_true", help="tiny model, for testing on CPU")
    p.add_argument("--no-compile", action="store_true", help="skip torch.compile (on by default on GPU)")
    p.add_argument("--ac", action="store_true", help="activation checkpointing per block (less memory, ~25%% slower)")
    p.add_argument("--wandb", default=None, help="W&B project name (optional)")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(Path(args.data) / "meta.json"))
    train = np.load(Path(args.data) / "train_tokens.npy", mmap_mode="r")
    topic = np.load(Path(args.data) / "train_topic.npy")
    val = np.load(Path(args.data) / "val_tokens.npy")
    val_topic = np.load(Path(args.data) / "val_topic.npy")
    T, sps = meta["num_topics"], meta["seqs_per_step"]

    rng = np.random.default_rng(args.seed if args.data_seed is None else args.data_seed)
    order, step_topic, pos = make_order(topic, sps, args.order, args.segment_steps, rng, args.mix_topics)
    assert np.array_equal(np.sort(order.ravel()), np.arange(len(topic))), "order is not a permutation"
    if args.order == "mix":
        for row in order:
            _, cnt = np.unique(topic[row], return_counts=True)
            assert len(cnt) == args.mix_topics and (cnt == sps // args.mix_topics).all(), "a mix step is uneven"
    if args.order == "blocked":
        assert all(len(np.unique(topic[row])) == 1 for row in order), "a blocked step mixes topics"
    np.save(out / "order.npy", order)
    steps = args.steps or len(order)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    cfg = smoke_config(meta["vocab_size"], meta["seq_len"]) if args.smoke else Config(
        vocab_size=meta["vocab_size"], seq_len=meta["seq_len"])
    if args.dense:
        cfg.dense_ffn = True
        args.balance = "none"
    model = Transformer(cfg).to(device)
    total, active = count_params(model)
    print(f"params: {total / 1e6:.1f}M total, {active / 1e6:.1f}M active; {steps} steps on {device}")
    balancer = Balancer(args.balance, model.moe_layers(), qb_window=args.qb_window)
    compile_on = device == "cuda" and not args.no_compile
    blocks = [torch.compile(b) if compile_on else b for b in model.layers]
    if args.ac:
        from functools import partial

        from torch.utils.checkpoint import checkpoint

        blocks = [partial(checkpoint, b, use_reentrant=False) for b in blocks]
    model.blocks = blocks
    ce_fn = torch.compile(_ce_sum) if compile_on else _ce_sum
    torch.backends.cuda.matmul.allow_tf32 = True

    decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and "embed" not in n]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2 or "embed" in n]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(args.beta1, 0.95), eps=1e-8, fused=device == "cuda")
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device == "cuda" else (
        lambda: torch.autocast("cpu", enabled=False))
    run_cfg = {**vars(args), "params_total": total, "params_active": active, "data_meta": meta}
    json.dump(run_cfg, open(out / "config.json", "w"), indent=1)
    wb = None
    if args.wandb:
        import wandb

        wb = wandb.init(project=args.wandb, name=out.name, config=run_cfg)

    f_steps, f_eval = open(out / "steps.jsonl", "w"), open(out / "eval.jsonl", "w")
    tokens_per_step = sps * meta["seq_len"]
    for step in range(steps):
        t0 = time.time()
        lr = lr_at(step, steps, args)
        for g in opt.param_groups:
            g["lr"] = lr
        loss_acc = torch.zeros((), device=device)
        rows = order[step]
        for i in range(0, sps, args.micro_bs):
            batch = torch.from_numpy(train[np.sort(rows[i : i + args.micro_bs])].astype(np.int64))
            batch = batch.pin_memory().to(device, non_blocking=True) if device == "cuda" else batch
            x, y = batch[:, :-1], batch[:, 1:]
            with amp():
                h, stats = model.hidden(x)
                loss = chunked_cross_entropy(h, model.head.weight, y, ce_fn=ce_fn) * (len(batch) / sps)
            loss.backward()
            balancer.record(stats)
            loss_acc += loss.detach()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        maxvio = balancer.end_step()
        loss_acc, gnorm = loss_acc.item(), gnorm.item()
        rec = {"step": step + 1, "lr": lr, "loss": loss_acc, "grad_norm": gnorm,
               "topic": int(step_topic[step]), "pos": int(pos[step]), "maxvio": maxvio,
               "tok_s": tokens_per_step / (time.time() - t0)}
        f_steps.write(json.dumps(rec) + "\n")
        if wb:
            wb.log({"loss": loss_acc, "grad_norm": gnorm, "maxvio_mean": float(_mean(maxvio)),
                    "maxvio_max": float(np.max(maxvio)) if maxvio else 0.0, "lr": lr}, step=step + 1)
        if (step + 1) % 10 == 0:
            print(f"step {step + 1:5d} loss {loss_acc:.4f} maxvio {_mean(maxvio):.3f} "
                  f"lr {lr:.2e} {rec['tok_s']:,.0f} tok/s", flush=True)
        if (step + 1) % args.eval_every == 0 or step + 1 == steps:
            per_topic, load = evaluate(model, val, val_topic, T, args.micro_bs, device, amp, ce_fn)
            ev = {"step": step + 1, "val_loss": float(np.mean(per_topic)), "val_loss_topic": per_topic, "load": load}
            f_eval.write(json.dumps(ev) + "\n")
            f_eval.flush()
            f_steps.flush()
            print(f"eval step {step + 1}: val loss {ev['val_loss']:.4f}", flush=True)
            if wb:
                wb.log({"val_loss": ev["val_loss"]}, step=step + 1)
    f_steps.close()
    f_eval.close()
    (out / "done").touch()
    if wb:
        wb.finish()


if __name__ == "__main__":
    main()
