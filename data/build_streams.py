"""Build one fixed set of training sequences, labelled by topic, plus a per-topic val set.

    python data/build_streams.py --pool data/lb_pool --out data/streams \
        --tokenizer assets/gpt2/tokenizer.json --steps 3000

Input: the document pool and clusters.npz from data/prepare_pool.py, embed.py and
cluster.py (the coarse label of each document is its topic).

Every training sequence holds tokens of one topic only. All runs read the same
sequences; train.py only changes their order. So a gap between "shuffle" and
"blocked" can only come from order. Each topic gets the same number of sequences,
a multiple of seqs_per_step * lcm(--segment-steps), so every blocked segment fills
whole steps and no sequence is left over in any condition.

Writes train_tokens.npy (uint16 [N, seq_len+1]), train_topic.npy [N] (sequences
grouped by topic), val_tokens.npy, val_topic.npy and meta.json.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def load_tokenizer(spec: str):
    """'bytes' (smoke tests, vocab 257) or a path to a HF tokenizer.json (GPT-2: vocab 50257)."""
    if spec == "bytes":
        return (lambda texts: [list(t.encode("utf-8")) for t in texts]), 256, 257
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(spec)
    eos = tok.token_to_id("<|endoftext|>")
    assert eos is not None, "tokenizer has no <|endoftext|> token"
    return (lambda texts: [e.ids for e in tok.encode_batch(texts, add_special_tokens=False)]), eos, tok.get_vocab_size()


def pack(doc_iter, encode, eos: int, n_rows: int, row_len: int, batch_docs: int = 2048) -> np.ndarray:
    """Concatenate documents (each followed by EOS) and cut n_rows rows of row_len tokens."""
    need = n_rows * row_len
    out = np.empty(need, dtype=np.uint16)
    filled, buf = 0, []
    for text in doc_iter:
        buf.append(text)
        if len(buf) < batch_docs:
            continue
        for ids in encode(buf):
            ids = ids + [eos]
            take = min(len(ids), need - filled)
            out[filled : filled + take] = ids[:take]
            filled += take
            if filled == need:
                return out.reshape(n_rows, row_len)
        buf = []
    for ids in encode(buf):
        ids = ids + [eos]
        take = min(len(ids), need - filled)
        out[filled : filled + take] = ids[:take]
        filled += take
        if filled == need:
            return out.reshape(n_rows, row_len)
    raise ValueError(f"topic ran out of documents: {filled:,} of {need:,} tokens")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pool", default="data/lb_pool")
    p.add_argument("--out", default="data/streams")
    p.add_argument("--tokenizer", default="assets/gpt2/tokenizer.json")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--seqs-per-step", type=int, default=128, help="128 x 2048 = 262,144 tokens per step")
    p.add_argument("--steps", type=int, default=3000, help="target total steps (rounded down to fit)")
    p.add_argument("--segment-steps", default="1,5,20", help="blocked segment lengths that must tile exactly")
    p.add_argument("--topics", type=int, default=0, help="keep only the largest N topics (0: all)")
    p.add_argument("--val-seqs-per-topic", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    pool, out = Path(args.pool), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    shards = sorted(pool.glob("pool-*.parquet"))
    n_tokens = np.concatenate([pq.read_table(s, columns=["n_tokens"]).column(0).to_numpy() for s in shards])
    coarse = np.load(pool / "clusters.npz")["coarse"]
    assert len(coarse) == len(n_tokens), "clusters.npz does not match the pool"

    sizes = {int(b): int(n_tokens[coarse == b].sum()) for b in np.unique(coarse)}
    topics = sorted(sizes, key=lambda b: -sizes[b])
    if args.topics:
        topics = topics[: args.topics]
    T = len(topics)
    unit = math.lcm(*[int(s) for s in args.segment_steps.split(",")])
    steps_per_topic = (args.steps // T) // unit * unit
    if steps_per_topic == 0:
        raise SystemExit(f"{T} topics x segments of {unit} steps do not fit in {args.steps} steps")
    train_rows = steps_per_topic * args.seqs_per_step
    row_len = args.seq_len + 1
    need = (train_rows + args.val_seqs_per_topic) * row_len
    small = [b for b in topics if sizes[b] < 1.02 * need]
    if small:
        raise SystemExit(f"topics {small} have too few tokens for {need:,}; use --topics or fewer --steps")

    encode, eos, vocab = load_tokenizer(args.tokenizer)
    offsets = np.concatenate([[0], np.cumsum([pq.ParquetFile(s).metadata.num_rows for s in shards])])
    rng = np.random.default_rng(args.seed)

    def docs_of(idx: np.ndarray):
        """Yield texts for pool indices idx, in that order (reads each shard once per call)."""
        by_shard = np.searchsorted(offsets, idx, side="right") - 1
        cache = {}
        for i, s in zip(idx, by_shard):
            if s not in cache:
                cache.clear()
                cache[s] = pq.read_table(shards[s], columns=["text"]).column(0)
            yield cache[s][int(i - offsets[s])].as_py()

    train = np.lib.format.open_memmap(out / "train_tokens.npy", "w+", np.uint16, (T * train_rows, row_len))
    val = np.empty((T * args.val_seqs_per_topic, row_len), np.uint16)
    for j, b in enumerate(topics):
        idx = rng.permutation(np.flatnonzero(coarse == b))
        val_need = 1.5 * args.val_seqs_per_topic * row_len  # n_tokens excludes EOS, so keep slack
        n_val_docs = int(np.searchsorted(np.cumsum(n_tokens[idx]), val_need)) + 1
        # Val documents are a random sample of the topic, disjoint from train documents.
        # Both are read in pool order so each shard is read once.
        val[j * args.val_seqs_per_topic : (j + 1) * args.val_seqs_per_topic] = pack(
            docs_of(np.sort(idx[:n_val_docs])), encode, eos, args.val_seqs_per_topic, row_len)
        train[j * train_rows : (j + 1) * train_rows] = pack(
            docs_of(np.sort(idx[n_val_docs:])), encode, eos, train_rows, row_len)
        print(f"topic {b:>3} ({j + 1}/{T}): {train_rows:,} train seqs, {args.val_seqs_per_topic} val seqs", flush=True)
    train.flush()
    np.save(out / "train_topic.npy", np.repeat(np.arange(T, dtype=np.int16), train_rows))
    np.save(out / "val_tokens.npy", val)
    np.save(out / "val_topic.npy", np.repeat(np.arange(T, dtype=np.int16), args.val_seqs_per_topic))
    meta = {"topics": topics, "num_topics": T, "seq_len": args.seq_len, "seqs_per_step": args.seqs_per_step,
            "steps": steps_per_topic * T, "steps_per_topic": steps_per_topic, "segment_unit": unit,
            "vocab_size": vocab, "eos": eos, "tokenizer": args.tokenizer, "seed": args.seed}
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    print(f"{T} topics x {steps_per_topic} steps = {meta['steps']} steps, "
          f"{meta['steps'] * args.seqs_per_step * args.seq_len / 1e9:.3f}B train tokens")


if __name__ == "__main__":
    main()
