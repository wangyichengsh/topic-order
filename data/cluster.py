"""Step 3: two-level spherical e-means (Faiss >= 1.16) over the pool embeddings.

    python data/cluster.py --pool data/lb_pool --k-fine 1024 --k-coarse 40

Level 1 clusters documents into --k-fine fine clusters; level 2 clusters the fine
centroids into --k-coarse buckets (hierarchical, as in Vo et al. 2024 and Marin's
5000 -> 40 lookup). Writes clusters.npz (doc fine/coarse labels, centroids,
fine->coarse map), buckets.json (docs and tokens per bucket) and
bucket_samples.txt (document openings per bucket, to check the clusters make sense).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from faiss.contrib.e_means import Emeans, NumpyEmeans


def run_emeans(x: np.ndarray, k: int, args, seed: int):
    if args.device == "cuda":
        xg = torch.from_numpy(x).cuda().to(torch.bfloat16)
        em = Emeans(x.shape[1], k, nepochs=args.nepochs, spherical=True, seed=seed, verbose=True)
        em.train(xg)
        _, labels = em.assign(xg)  # exact nearest final centroid
        return em.centroids.float().cpu().numpy(), labels.cpu().numpy().astype(np.int32)
    em = NumpyEmeans(x.shape[1], k, nepochs=args.nepochs, spherical=True, seed=seed)
    em.train(x.astype(np.float32))
    _, labels = em.assign(x.astype(np.float32))
    return np.asarray(em.centroids, dtype=np.float32), np.asarray(labels).astype(np.int32).ravel()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pool", default="data/lb_pool")
    p.add_argument("--k-fine", type=int, default=1024)
    p.add_argument("--k-coarse", type=int, default=40)
    p.add_argument("--nepochs", type=float, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--samples-per-bucket", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    pool = Path(args.pool)
    shards = sorted(pool.glob("pool-*.parquet"))
    embs = [np.load(s.with_name(s.name.replace("pool-", "emb-").replace(".parquet", ".npy")))
            for s in shards]
    x = np.concatenate(embs)
    n_tokens = np.concatenate([pq.read_table(s, columns=["n_tokens"]).column(0).to_numpy()
                               for s in shards])
    print(f"{x.shape[0]:,} docs, dim {x.shape[1]}, {int(n_tokens.sum()):,} tokens", flush=True)

    fine_c, fine = run_emeans(x, args.k_fine, args, args.seed)
    fine_c /= np.linalg.norm(fine_c, axis=1, keepdims=True).clip(min=1e-12)
    coarse_c, fine_to_coarse = run_emeans(fine_c.astype(np.float16), args.k_coarse, args, args.seed + 1)
    coarse = fine_to_coarse[fine]

    np.savez(pool / "clusters.npz", fine=fine, coarse=coarse, fine_to_coarse=fine_to_coarse,
             fine_centroids=fine_c, coarse_centroids=coarse_c)
    buckets = []
    for b in range(args.k_coarse):
        sel = coarse == b
        buckets.append({"bucket": b, "docs": int(sel.sum()), "tokens": int(n_tokens[sel].sum()),
                        "fine_clusters": int((fine_to_coarse == b).sum())})
    buckets.sort(key=lambda r: -r["tokens"])
    json.dump(buckets, open(pool / "buckets.json", "w"), indent=1)
    tok = np.array([r["tokens"] for r in buckets], dtype=float)
    share = tok / tok.sum()
    print(f"buckets: largest {share[0]:.1%}, smallest {share[-1]:.2%} of tokens; "
          f"normalized entropy {-(share * np.log(share + 1e-30)).sum() / np.log(len(share)):.3f}")

    rng = np.random.default_rng(args.seed)
    offsets = np.cumsum([0] + [len(e) for e in embs])
    with open(pool / "bucket_samples.txt", "w") as f:
        for r in buckets:
            idx = np.flatnonzero(coarse == r["bucket"])
            f.write(f"=== bucket {r['bucket']}: {r['docs']:,} docs, {r['tokens']:,} tokens\n")
            for i in rng.choice(idx, size=min(args.samples_per_bucket, len(idx)), replace=False):
                s = int(np.searchsorted(offsets, i, side="right") - 1)
                text = pq.read_table(shards[s], columns=["text"]).column(0)[int(i - offsets[s])].as_py()
                f.write("  - " + " ".join(text.split())[:160] + "\n")
    print(f"wrote {pool / 'clusters.npz'}, buckets.json, bucket_samples.txt")


if __name__ == "__main__":
    main()
