"""Write a tiny synthetic pool (4 topics) in the format data/build_streams.py reads.

    python tests/make_toy_pool.py --out /tmp/toy_pool
"""

import argparse
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="/tmp/toy_pool")
    p.add_argument("--docs", type=int, default=4000)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    vocab = [["apple", "pear", "plum", "fig"], ["rust", "gcc", "llvm", "jit"],
             ["goal", "kick", "match", "pitch"], ["violin", "piano", "chord", "tempo"]]
    topic = rng.integers(0, 4, args.docs)
    texts = [" ".join(rng.choice(vocab[t], 40)) for t in topic]
    half = args.docs // 2
    for s, sl in enumerate([slice(0, half), slice(half, None)]):
        pq.write_table(pa.table({"id": np.arange(args.docs)[sl], "text": texts[sl],
                                 "n_tokens": [len(t.encode()) for t in texts[sl]]}),
                       out / f"pool-{s:05d}.parquet")
    np.savez(out / "clusters.npz", coarse=topic.astype(np.int32), fine=topic.astype(np.int32))
    print(f"wrote {args.docs} docs in 4 topics to {out}")


if __name__ == "__main__":
    main()
