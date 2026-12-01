"""Step 2: embed every pool document with Harrier (last-token pooling, L2-normalized).

    python data/embed.py --pool data/lb_pool --max-len 256
    python data/embed.py --pool data/lb_pool --benchmark 20000   # time it first

Writes emb-XXXXX.npy (float16, [docs, dim]) next to each pool shard; finished
shards are skipped. Documents need no instruction prefix (Harrier model card).
Each document is cut to its first --max-len model tokens, enough to place a web
page in a topic cluster.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer


def load_model(args):
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "right"
    if args.random_weights:  # pipeline test without downloading weights
        config = AutoConfig.from_pretrained(args.model)
        model = AutoModel.from_config(config)
    else:
        model = AutoModel.from_pretrained(args.model, dtype=torch.bfloat16)
    model = model.to(args.device, dtype=torch.bfloat16 if args.device == "cuda" else torch.float32)
    return tokenizer, model.eval()


@torch.inference_mode()
def embed_texts(texts, tokenizer, model, args) -> np.ndarray:
    enc = tokenizer(texts, max_length=args.max_len, truncation=True, padding=False)
    ids = enc["input_ids"]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    out = np.zeros((len(ids), model.config.hidden_size), dtype=np.float16)
    pad = tokenizer.pad_token_id
    i = 0
    while i < len(order):
        # batch of similar lengths, capped by padded token count
        longest = len(ids[order[min(i + args.batch_docs, len(order)) - 1]])
        bs = max(1, min(args.batch_docs, args.batch_tokens // max(longest, 1)))
        idx = order[i : i + bs]
        width = max(len(ids[j]) for j in idx)
        x = torch.full((len(idx), width), pad, dtype=torch.long)
        mask = torch.zeros((len(idx), width), dtype=torch.long)
        for r, j in enumerate(idx):
            x[r, : len(ids[j])] = torch.tensor(ids[j])
            mask[r, : len(ids[j])] = 1
        x, mask = x.to(args.device), mask.to(args.device)
        hidden = model(input_ids=x, attention_mask=mask).last_hidden_state
        last = mask.sum(dim=1) - 1  # right padding: last real token
        emb = hidden[torch.arange(len(idx), device=hidden.device), last]
        emb = F.normalize(emb.float(), p=2, dim=1)
        out[idx] = emb.cpu().numpy().astype(np.float16)
        i += bs
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pool", default="data/lb_pool")
    p.add_argument("--model", default="microsoft/harrier-oss-v1-0.6b")
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--batch-tokens", type=int, default=65536)
    p.add_argument("--batch-docs", type=int, default=512)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--benchmark", type=int, default=0, help="embed N docs of shard 0, report speed, exit")
    p.add_argument("--random-weights", action="store_true", help="pipeline test only")
    args = p.parse_args()

    tokenizer, model = load_model(args)
    shards = sorted(Path(args.pool).glob("pool-*.parquet"))
    if not shards:
        raise SystemExit(f"no pool shards in {args.pool}")
    if args.benchmark:
        texts = pq.read_table(shards[0], columns=["text"]).column("text").to_pylist()[: args.benchmark]
        t0 = time.time()
        embed_texts(texts, tokenizer, model, args)
        dt = time.time() - t0
        total = sum(pq.read_metadata(s).num_rows for s in shards)
        print(f"{len(texts)} docs in {dt:.1f}s = {len(texts) / dt:.0f} docs/s; "
              f"full pool of {total:,} docs ~ {total / (len(texts) / dt) / 3600:.1f} h")
        return
    for shard in shards:
        dst = shard.with_name(shard.name.replace("pool-", "emb-").replace(".parquet", ".npy"))
        if dst.exists():
            continue
        texts = pq.read_table(shard, columns=["text"]).column("text").to_pylist()
        t0 = time.time()
        emb = embed_texts(texts, tokenizer, model, args)
        np.save(dst.with_suffix(".tmp.npy"), emb)
        dst.with_suffix(".tmp.npy").rename(dst)
        print(f"{shard.name}: {len(texts)} docs in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
