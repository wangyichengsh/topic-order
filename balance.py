"""Expert-bias load balancing, applied once per optimizer step (no auxiliary loss).

qb    Quantile Balancing (Kimi K3). For each expert e, the next step's bias is the
      K/E quantile over the step's tokens of  tau_t - s_{t,e},  where tau_t is the
      (K+1)-th largest biased score of token t; then centered. On one GPU the global
      batch is all microbatches of the step, so the quantile is computed exactly
      (kthvalue) instead of from Kimi's cross-rank histogram. No step size.
      --qb-window W > 1: the bias is the mean of the last W per-step QB estimates, so
      balance is enforced over W steps rather than within each step. With single-topic
      steps and W = number of topics, that is balance over the topic mixture, which
      leaves experts free to specialize by topic.
sign  DeepSeek-V3 loss-free balancing: b_e += gamma * sign(mean load - load_e), centered.
none  Bias stays 0 (logs only).

MaxVio of a step = max_e load_e / mean load - 1, computed on that step's tokens with
the bias that was in force during the step.

Usage per optimizer step:  begin_step(); record(stats) after each microbatch; end_step().
Statistics stay on the GPU until end_step, which syncs once.
"""

from collections import deque

import torch


class Balancer:
    def __init__(self, rule: str, moe_layers, sign_gamma: float = 1e-3, qb_window: int = 1):
        assert rule in ("qb", "sign", "none")
        self.rule, self.layers, self.gamma = rule, moe_layers, sign_gamma
        self.history = [deque(maxlen=qb_window) for _ in moe_layers]
        for m in moe_layers:
            m.collect_margins = rule == "qb"
        self.begin_step()

    def begin_step(self):
        self.load = [None] * len(self.layers)
        self.margins = [[] for _ in self.layers]

    def record(self, stats):
        """stats: one (counts [E], margins [n, E] or None) per MoE layer, from model.forward."""
        for i, (counts, margins) in enumerate(stats):
            self.load[i] = counts if self.load[i] is None else self.load[i] + counts
            if margins is not None:
                self.margins[i].append(margins)

    @torch.no_grad()
    def end_step(self) -> list:
        """Update every layer's bias from this step's statistics; return MaxVio per layer."""
        if not self.layers:  # dense control
            return []
        load = torch.stack(self.load).float()  # [layers, E]
        maxvio = (load.max(1).values / load.mean(1) - 1).tolist()
        for i, m in enumerate(self.layers):
            if self.rule == "qb":
                margins = torch.cat(self.margins[i]).t().contiguous()  # [E, N]
                k = max(1, round(m.K / m.E * margins.shape[1]))
                self.history[i].append(margins.kthvalue(k, dim=1).values)
                b = torch.stack(tuple(self.history[i])).mean(0)
                m.bias.copy_(b - b.mean())
            elif self.rule == "sign":
                m.bias.add_(self.gamma * torch.sign(load[i].mean() - load[i]).to(m.bias.device))
                m.bias.sub_(m.bias.mean())
        self.begin_step()
        return maxvio
