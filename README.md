English | [中文](README.zh-CN.md)

# Does the order of pretraining data affect model quality?

Pretraining usually keeps every batch at the same mixture as the full dataset, in shuffled order. If each batch instead holds a single topic, the loss on a mixed-topic validation set gets worse by about 0.16, and all 16 topics get worse without exception.

What matters is not the order but **how many topics each step's batch mixes**:

- Training one topic for 20 steps in a row is as bad as switching topic every step.
- A dense model, changes to MoE load balancing, and larger Adam momentum all fail to close the gap.
- Mixing enough topics within each step removes it. In our setup, 8 topics per step is indistinguishable from random shuffling, and 16 topics in equal shares is slightly better.

This is the companion experiment to the blog post 《关于预训练的一些想法》 ("Some thoughts on pretraining").

## 1. Single-topic batches make every topic worse

### Setup

We cluster C4 documents into 16 topics and build one fixed set of training sequences: 2048 tokens each, one topic per sequence, the same number of sequences per topic. Every condition trains on **exactly the same sequences** in a different arrangement; the training script checks this at start-up.

| Condition | Each step (128 sequences) | Order |
| --- | --- | --- |
| shuffle | drawn at random, mixing topics | global random shuffle |
| blocked20 | all from one topic | each topic for 20 consecutive steps, then the next topic |
| blocked1 | all from one topic | a different topic every step |

The model is a DeepSeek-V3-style MoE with 209.5M total and 88.4M active parameters, trained for 2880 steps (about 0.75B tokens). Each condition runs with 2 seeds; for a given seed, every condition starts from the same initialization. Full details are in section 5.

### Results

| Condition | Final val loss | Gap to shuffle (paired by seed) | Topics worse |
| --- | --- | --- | --- |
| shuffle | 3.525 ± 0.024 | – | – |
| blocked20 | 3.684 ± 0.023 | +0.159 ± 0.001 | 16 / 16 |
| blocked1 | 3.689 ± 0.038 | +0.163 ± 0.021 | 16 / 16 |

![Single-topic batches make every topic worse](figures/fig1_gap_all_topics.png)

Validation loss is the mean over the 16 topics, each measured on documents held out from training. "Paired by seed" means blocked minus shuffle under the same seed, averaged over the two seeds; pairing cancels the noise that comes from initialization.

### Inside blocked20

During blocked20 training, both loss and MaxVio cycle with a 20-step period:

- **Adaptation within a segment.** After removing the overall downward trend, train loss falls steadily from +0.143 at the first step of a segment to −0.096 at the last: the model keeps moving toward the current topic for all 20 steps.
- **Forgetting.** The longer since a topic was last trained, the higher its validation loss (correlation +0.29).
- **Routing.** MaxVio jumps to 0.46 on the first step after a switch and returns to the shuffle level (about 0.13) within about 6 steps.

![Train loss and MaxVio within a blocked20 segment](figures/fig2_blocked20_segment.png)

None of these explains the loss gap. blocked1 switches topic every step, so it shows no within-segment adaptation and its forgetting correlation is only +0.05, yet its final loss is as bad as blocked20's.

## 2. Can changes to the model or optimizer prevent it?

We keep the blocked1 data order and change one thing at a time, each compared with shuffle under the same change:

| Change | shuffle | blocked1 | Gap | Tests whether |
| --- | --- | --- | --- | --- |
| none (MoE + QB balancing) | 3.525 | 3.689 | +0.163 ± 0.021 | baseline |
| dense model (same active size, no router) | 3.637 | 3.830 | +0.193 ± 0.043 | the effect is specific to MoE |
| QB bias averaged over the last 16 steps | 3.520 | 3.663 | +0.143 ± 0.019 | per-step balancing stops experts from specializing by topic |
| Adam β1 raised from 0.9 to 0.98 | 3.560 | 3.764 | +0.204 ± 0.005 | averaging across steps in the optimizer can replace mixing within a batch |

![Changing the model or optimizer does not close the gap](figures/fig3_interventions.png)

None of them closes the gap:

- **Not specific to MoE.** The dense model loses as much, slightly more.
- **Not routing imbalance.** blocked1's MaxVio (0.545) is more than three times blocked20's (0.167), yet their losses are the same.
- **Not the balancer blocking expert specialization.** Averaging the bias over 16 steps (one step of each topic in blocked1) balances the topic mix as a whole. The gap moves only from 0.163 to 0.143, less than the seed noise, and topic–expert mutual information stays at 0.006: experts did not start specializing by topic.
- **Momentum does not substitute for mixing.** With β1 = 0.98, momentum averages about 50 steps, which spans every topic, yet the gap grew. This β1 also made shuffle itself worse by 0.035, so it is not a good setting in its own right.
- **Not gradient clipping.** After step 200, every condition clips on fewer than 0.4% of steps.

## 3. Mixing topics within each step closes the gap

Keeping everything else fixed, each step holds exactly m topics, 128/m sequences each. m = 1 is blocked1; m = 16 puts all 16 topics in equal shares into every step (stratified sampling).

| Topics per step m | Final val loss | Gap to shuffle | Topics worse | MaxVio |
| --- | --- | --- | --- | --- |
| 1 | 3.689 | +0.163 ± 0.021 | 16 / 16 | 0.545 |
| 2 | 3.589 | +0.064 ± 0.002 | 16 / 16 | 0.439 |
| 4 | 3.561 | +0.036 ± 0.017 | 16 / 16 | 0.337 |
| 8 | 3.532 | +0.006 ± 0.009 | 15 / 16 | 0.224 |
| 16 | 3.516 | −0.010 ± 0.008 | 0 / 16 | 0.115 |
| shuffle | 3.525 | – | – | 0.127 |

![Mixing topics within each step closes the gap](figures/fig4_topics_per_step.png)

The gap shrinks steadily as m grows and is within seed noise at m = 8. At m = 16 no topic is worse than under shuffle, possibly because topic counts in a randomly shuffled batch still fluctuate while stratified batches are exact. That advantage is only about one standard deviation, so it is suggestive at best.

## 4. Conclusions and a conjecture

**Conclusion.** In our setup, pretraining quality depends not on the order of the data but on the topic composition of each step's batch. Single-topic batches make every topic worse; mixing enough topics within each step removes the effect.

**Conjectured cause: gradient noise from single-topic batches.** A step's gradient should approximate the average gradient over all topics. When a step draws only m of the 16 topics, the differences between topics do not cancel within the batch, and the step's gradient leans toward those few topics.

- Under sampling without replacement, the variance of that deviation is proportional to (1/m − 1/16)·16/15, which is exactly 0 at m = 16. Fitting this with a single free coefficient to the 5 points above gives R² = 0.99 (red line in the figure).
- The effect of such noise on final loss usually scales with the learning rate. During learning-rate decay, the blocked20 gap shrank from 0.224 at step 2400 to 0.159 at the end, consistent with this.
- One thing remains unexplained: if it is noise, why doesn't more momentum, averaging across steps inside the optimizer, help? One possibility is Adam's second moment. With single-topic batches, the differences between topic gradients are counted into the second-moment estimate, inflating it and changing each coordinate's effective step size; β1 only affects the first moment and cannot fix that. This is untested; an optimizer without a per-coordinate second moment (such as Muon or SGD) would test it.

**Recommendations.**

- Make every step's batch mix as many topics or data sources as possible. In our setup, at least 8 topics per step (half of the 16) was enough; where possible, stratify so every source has an equal share in each step.
- If data is sharded by source (for example, one domain per file), make sure the data loader draws each step from many shards rather than reading one shard to the end before the next.
- With data parallelism, gradients are averaged across devices before the update, so what should matter is the composition of the global batch. Even if each device reads one source, a well-mixed global batch should be fine. This is an inference we have not tested.

**Limitations.**

- One model size (88.4M active parameters), one training length (0.75B tokens), one learning rate, and only C4 data.
- Two seeds per condition, so differences around 0.01 cannot be resolved.
- The 16 topics come from clustering; how different the topics are directly affects how strong the effect is.

## 5. Experimental details

| Item | Setting |
| --- | --- |
| Data | 5M C4 documents embedded with Harrier (microsoft/harrier-oss-v1-0.6b), clustered into 1024 fine clusters and then merged into 16 topics |
| Training sequences | 2048 tokens, one topic each; 180 steps' worth per topic, 2880 steps and about 0.75B tokens in total |
| Validation | 16 sequences per topic from documents held out of training; we report the mean loss over the 16 topics |
| Model | DeepSeek-V3-style MoE: 12 layers (1 dense + 11 MoE), dim 512, MLA attention, 32 routed experts (top-4) + 1 shared expert, 209.5M total / 88.4M active parameters, GPT-2 vocabulary |
| Load balancing | No auxiliary loss. Quantile Balancing (Kimi K3): each expert's bias is the K/E quantile of τ_t − s_{t,e} over the step's tokens, computed exactly on one GPU |
| Optimizer | AdamW, lr 1.5e-3, β = (0.9, 0.95), weight decay 0.1, gradient clipping 1.0; 200 warmup steps, cosine decay to 0.1× over the last 20% |
| Per step | 128 sequences × 2048 tokens = 262,144 tokens |
| Seeds | 2 per condition; for a given seed, every condition shares the initialization and the data random seed, so conditions can be compared pair by pair |

Metrics:

- **Validation loss**: the main metric, measured every 100 steps.
- **Paired gap**: the difference from shuffle under the same seed.
- **Per-topic gap**: the gap for each of the 16 topics, and how many got worse.
- **MaxVio**: how far the busiest expert's load exceeds the average load.
- **Topic–expert mutual information**: how much experts specialize by topic, normalized by log E.
- **Forgetting correlation**: correlation between a topic's validation loss and the number of steps since it was last trained.
- **Within-segment train loss**: train loss by position within a segment, after removing the overall trend.

## 6. Reproduce

```bash
pip install -r requirements.txt
# put GPT-2's tokenizer.json in assets/gpt2/

# 1. document pool and topic labels
python data/prepare_pool.py --out data/lb_pool --num-docs 5000000
python data/embed.py --pool data/lb_pool --max-len 256
python data/cluster.py --pool data/lb_pool --k-fine 1024 --k-coarse 16
less data/lb_pool/bucket_samples.txt          # spot-check sample documents for each topic

# 2. the fixed training sequences
python data/build_streams.py --pool data/lb_pool --out data/streams --steps 3000 --segment-steps 1,5,20

# 3. training (2 seeds each)
ORDERS="shuffle blocked20 blocked1" bash run.sh                        # section 1
bash run_controls.sh                                                  # section 2: dense, QB window
TAG=qb_b098 EXTRA="--beta1 0.98" ORDERS="shuffle blocked1" bash run.sh # section 2: beta1
ORDERS="mix2 mix4 mix8 mix16" bash run.sh                             # section 3

# 4. summary
python analyze.py runs                        # runs/summary.md and diagnostic plots
python figures/make_figures.py                # the README figures (numbers copied from summary.md)
```

On one RTX 5090, each run takes about an hour (about 190k tokens/s). The first dozen steps include `torch.compile` time. If memory runs out, try `--micro-bs 8`, then `--ac`. Add `--wandb <project>` to log to W&B.

Quick check on CPU:

```bash
python tests/test_core.py
python tests/make_toy_pool.py --out /tmp/toy_pool
python data/build_streams.py --pool /tmp/toy_pool --out /tmp/toy --tokenizer bytes \
  --seq-len 64 --seqs-per-step 8 --steps 40 --segment-steps 1,5 --val-seqs-per-topic 4
DATA=/tmp/toy OUT=/tmp/toy_runs ORDERS="shuffle blocked1 mix2" SEEDS=1 \
  EXTRA="--smoke --micro-bs 4 --eval-every 10 --warmup 5" bash run.sh
```

## Files

```
data/prepare_pool.py    C4 document pool (parquet)
data/embed.py           document embeddings
data/cluster.py         two-level clustering into topic labels
data/build_streams.py   fixed training and validation sequences, packed by topic
model.py                DeepSeek-V3-style MoE (grouped GEMM, torch.compile-ready)
balance.py              QB / sign load balancing and MaxVio
train.py                one run: data order (shuffle / blocked / mix) × model and optimizer settings × seed
analyze.py              summary table, paired gaps, per-topic gaps, diagnostic plots
run.sh                  experiment grid (ORDERS / TAG / EXTRA / SEEDS)
run_controls.sh         the dense and QB-window controls
figures/                README figures and the script that draws them
tests/                  unit tests and toy data
```

## Appendix: earlier version

This experiment started on torchtitan as a comparison of load-balancing rules, with 40 topics. That version also saw single-topic batches worsen validation loss, by about 0.23, and also found that halving MaxVio with a linear bias update left the loss unchanged. This repository is a rewrite in plain PyTorch for one GPU: it guarantees that every condition trains on the same sequences, and it uses 16 topics so each topic recurs more often during training. Because the implementations differ (for example, attention here has no document-level mask), numbers from the two versions are not directly comparable.
