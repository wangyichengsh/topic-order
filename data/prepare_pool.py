"""Step 1: write a document pool to parquet shards (id, text, n_tokens).

    python data/prepare_pool.py --out data/lb_pool --num-docs 5000000

Reads C4 en/train in order (streaming) unless --local-json is given. n_tokens is
the GPT-2 token count the training run will see (text only, no BOS/EOS). C4 is
already cleaned, so this pool keeps cleaning fixed and only the mixture changes
between data conditions. Finished shards are skipped, so the script resumes.
"""

import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer


def iter_docs(args):
    if args.local_json:
        with open(args.local_json) as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)["text"]
        return
    from datasets import load_dataset

    stream = load_dataset("allenai/c4", "en", split="train", streaming=True)
    for row in stream:
        yield row["text"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/lb_pool")
    p.add_argument("--num-docs", type=int, default=5_000_000)
    p.add_argument("--shard-docs", type=int, default=250_000)
    p.add_argument("--tokenizer", default="assets/gpt2/tokenizer.json")
    p.add_argument("--local-json", default=None, help="JSONL with a text field (for tests)")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(args.tokenizer)
    num_shards = -(-args.num_docs // args.shard_docs)
    done = {s for s in range(num_shards) if (out / f"pool-{s:05d}.parquet").exists()}

    shard, buf, doc_id = 0, [], 0
    for text in iter_docs(args):
        if doc_id >= args.num_docs:
            break
        if shard not in done:
            buf.append(text)
        doc_id += 1
        if doc_id % args.shard_docs == 0 or doc_id == args.num_docs:
            if shard not in done and buf:
                first = shard * args.shard_docs
                counts = [len(e.ids) for e in tok.encode_batch(buf, add_special_tokens=False)]
                table = pa.table(
                    {
                        "id": pa.array(range(first, first + len(buf)), pa.int64()),
                        "text": pa.array(buf, pa.large_string()),
                        "n_tokens": pa.array(counts, pa.int32()),
                    }
                )
                pq.write_table(table, out / f"pool-{shard:05d}.parquet")
                print(f"shard {shard}: {len(buf)} docs, {sum(counts):,} tokens", flush=True)
            shard, buf = shard + 1, []
    if buf:  # local file shorter than --num-docs
        first = shard * args.shard_docs
        counts = [len(e.ids) for e in tok.encode_batch(buf, add_special_tokens=False)]
        pq.write_table(
            pa.table(
                {
                    "id": pa.array(range(first, first + len(buf)), pa.int64()),
                    "text": pa.array(buf, pa.large_string()),
                    "n_tokens": pa.array(counts, pa.int32()),
                }
            ),
            out / f"pool-{shard:05d}.parquet",
        )
        print(f"shard {shard}: {len(buf)} docs, {sum(counts):,} tokens", flush=True)


if __name__ == "__main__":
    main()
