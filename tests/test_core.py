"""Checks that do not need data:  python tests/test_core.py"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from balance import Balancer  # noqa: E402
from model import MoE, smoke_config  # noqa: E402
from train import make_mix_order, make_order  # noqa: E402


def test_qb_converges_on_a_fixed_batch():
    """QB refits every bias at once, so on a fixed batch it reaches balance in a few steps."""
    torch.manual_seed(0)
    c = smoke_config(256, 64)
    c.num_experts, c.top_k = 32, 4
    m = MoE(c)
    with torch.no_grad():
        m.router.weight.normal_(std=2 / c.dim ** 0.5)  # skewed but not saturated routing
    x = torch.randn(16384, c.dim) + 0.5 * torch.randn(1, c.dim)
    bal = Balancer("qb", [m])
    hist = []
    for _ in range(6):
        idx, _, margins = m.route(x)
        bal.record([(torch.bincount(idx.flatten(), minlength=m.E), margins)])
        hist.append(bal.end_step()[0])
    print("QB on a fixed batch, MaxVio per step:", [round(v, 3) for v in hist])
    assert hist[0] > 1.0 and hist[-1] < 0.1


def test_orders_are_permutations_of_the_same_sequences():
    T, sps, steps_per_topic, seg = 6, 8, 20, 5
    topic = np.repeat(np.arange(T), steps_per_topic * sps)
    rng = np.random.default_rng(3)
    o_sh, _, _ = make_order(topic, sps, "shuffle", seg, rng)
    o_bl, st, pos = make_order(topic, sps, "blocked", seg, rng)
    assert np.array_equal(np.sort(o_sh.ravel()), np.sort(o_bl.ravel()))
    assert all(len(set(topic[r])) == 1 for r in o_bl)
    assert all((topic[r] == t).all() for r, t in zip(o_bl, st))
    starts = st[pos == 0]
    assert (starts[1:] != starts[:-1]).all(), "same topic in two consecutive segments"
    mixed = np.mean([len(set(topic[r])) for r in o_sh])
    print(f"orders OK: shuffle steps hold {mixed:.1f} topics on average, blocked steps hold 1")


def test_mix_steps_hold_m_topics_in_equal_shares():
    T, sps = 16, 128
    topic = np.repeat(np.arange(T), 20 * sps)
    rng = np.random.default_rng(0)
    for m in (1, 2, 4, 8, 16):
        order, _, _ = make_mix_order(topic, sps, m, rng)
        assert np.array_equal(np.sort(order.ravel()), np.arange(len(topic)))
        for row in order:
            _, cnt = np.unique(topic[row], return_counts=True)
            assert len(cnt) == m and (cnt == sps // m).all()
    print("mix orders OK for m = 1, 2, 4, 8, 16")


if __name__ == "__main__":
    test_qb_converges_on_a_fixed_batch()
    test_orders_are_permutations_of_the_same_sequences()
    test_mix_steps_hold_m_topics_in_equal_shares()
