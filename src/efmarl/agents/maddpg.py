"""MADDPG with recurrent actors, hybrid actions and credibility-weighted LLM
guidance (Section 3.5, Eqs. 25-31; hyper-parameters of Section 4.2).

Actor  : GRU(128) -> FC(128) -> FC(64) -> {tanh head: dQ in [-1,1]; logits head: iota}
Critic : Q_i(o_1, o_2, a_1, a_2) -> FC(512) -> ReLU -> FC(256) -> ReLU -> linear
Replay : contiguous sequences of length L = 24, recurrent state zero-initialised.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class AgentCfg:
    gru_hidden: int = 128
    actor_fc: tuple = (128, 64)
    critic_fc: tuple = (512, 256)
    seq_len: int = 24
    buffer: int = 200_000
    batch: int = 256
    lr_actor: float = 1e-4
    lr_critic: float = 1e-3
    gamma: float = 0.99
    tau: float = 0.005
    noise_start: float = 0.1
    noise_end: float = 0.01
    gumbel_temp_start: float = 1.0
    gumbel_temp_end: float = 0.5
    warmup_steps: int = 2000
    update_every: int = 2
    lambda_g: float = 0.5
    episodes: int = 1000
    use_info_action: bool = True


class Actor(nn.Module):
    def __init__(self, obs_dim, cfg: AgentCfg):
        super().__init__()
        self.gru = nn.GRU(obs_dim, cfg.gru_hidden, batch_first=True)
        layers, d = [], cfg.gru_hidden
        for h in cfg.actor_fc:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.body = nn.Sequential(*layers)
        self.cont = nn.Linear(d, 1)
        self.disc = nn.Linear(d, 2)

    def forward(self, x, h=None):
        z, h = self.gru(x, h)
        z = self.body(z)
        return torch.tanh(self.cont(z)).squeeze(-1), self.disc(z), h


class Critic(nn.Module):
    def __init__(self, in_dim, cfg: AgentCfg):
        super().__init__()
        layers, d = [], in_dim
        for h in cfg.critic_fc:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers += [nn.Linear(d, 1)]          # linear output: negative values allowed
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class SequenceReplay:
    def __init__(self, capacity):
        self.capacity, self.episodes, self.size = capacity, [], 0

    def add_episode(self, ep: dict):
        self.episodes.append({k: np.asarray(v) for k, v in ep.items()})
        self.size += len(ep["r1"])
        while self.size > self.capacity and len(self.episodes) > 1:
            self.size -= len(self.episodes.pop(0)["r1"])

    def sample(self, batch, L):
        out = {k: [] for k in self.episodes[0]}
        for _ in range(batch):
            ep = random.choice(self.episodes)
            n = len(ep["r1"])
            s = random.randint(0, max(0, n - L))
            for k, v in ep.items():
                seg = v[s:s + L + (1 if k.startswith("o") else 0)]
                need = L + (1 if k.startswith("o") else 0)
                if len(seg) < need:               # pad short episodes by repeating the last row
                    seg = np.concatenate([seg, np.repeat(seg[-1:], need - len(seg), axis=0)])
                out[k].append(seg)
        return {k: torch.as_tensor(np.stack(v), dtype=torch.float32) for k, v in out.items()}


class MADDPG:
    def __init__(self, obs_dims, cfg: AgentCfg, device="cpu", guidance=True):
        self.cfg, self.dev, self.guidance = cfg, device, guidance
        self.actors = [Actor(d, cfg).to(device) for d in obs_dims]
        self.actors_t = [Actor(d, cfg).to(device) for d in obs_dims]
        cin = sum(obs_dims) + 2 * 3
        self.critics = [Critic(cin, cfg).to(device) for _ in obs_dims]
        self.critics_t = [Critic(cin, cfg).to(device) for _ in obs_dims]
        for a, at in zip(self.actors, self.actors_t):
            at.load_state_dict(a.state_dict())
        for c, ct in zip(self.critics, self.critics_t):
            ct.load_state_dict(c.state_dict())
        self.opt_a = [torch.optim.Adam(a.parameters(), lr=cfg.lr_actor) for a in self.actors]
        self.opt_c = [torch.optim.Adam(c.parameters(), lr=cfg.lr_critic) for c in self.critics]
        self.replay = SequenceReplay(cfg.buffer)
        self.steps, self.episode = 0, 0
        self.h = [None, None]
        self._ep = None
        self.last_losses = {}

    # ------------------------------------------------------------------ schedules
    def _frac(self):
        return min(1.0, self.episode / max(1, self.cfg.episodes - 1))

    def noise(self):
        c = self.cfg
        return c.noise_start + (c.noise_end - c.noise_start) * self._frac()

    def gtemp(self):
        c = self.cfg
        return c.gumbel_temp_start + (c.gumbel_temp_end - c.gumbel_temp_start) * self._frac()

    # ------------------------------------------------------------------ acting
    def reset(self):
        self.h = [None, None]
        self._ep = {k: [] for k in ("o1", "o2", "a1", "a2", "i1", "i2", "r1", "r2", "d", "c1", "c2", "g1", "g2")}

    @torch.no_grad()
    def act(self, obs, infos, t, explore=False):
        acts = []
        for i, (actor, o) in enumerate(zip(self.actors, obs)):
            x = torch.as_tensor(o, dtype=torch.float32, device=self.dev)[None, None]
            a, logits, self.h[i] = actor(x, self.h[i])
            a = float(a.item())
            if explore:
                a = float(np.clip(a + np.random.normal(0, self.noise()), -1, 1))
                iota = int(F.gumbel_softmax(logits[0, 0], tau=self.gtemp(), hard=True)[1].item())
            else:
                iota = int(torch.argmax(logits[0, 0]).item())
            if not self.cfg.use_info_action:
                iota = 0
            acts.append((a, iota))
        return acts

    def on_transition(self, obs, acts, rewards, obs_next, done, infos):
        e = self._ep
        if not e["o1"]:
            e["o1"].append(obs[0]); e["o2"].append(obs[1])
        e["o1"].append(obs_next[0]); e["o2"].append(obs_next[1])
        e["a1"].append(acts[0][0]); e["a2"].append(acts[1][0])
        e["i1"].append(acts[0][1]); e["i2"].append(acts[1][1])
        e["r1"].append(rewards[0]); e["r2"].append(rewards[1]); e["d"].append(float(done))
        e["c1"].append(infos[0].get("c", 0.0) if self.guidance else 0.0)
        e["c2"].append(infos[1].get("c", 0.0) if self.guidance else 0.0)
        e["g1"].append(infos[0].get("dq_llm", 0.0)); e["g2"].append(infos[1].get("dq_llm", 0.0))
        self.steps += 1
        if (self.steps > self.cfg.warmup_steps and self.steps % self.cfg.update_every == 0
                and self.replay.episodes):
            self.update()

    def end_episode(self):
        self.replay.add_episode(self._ep)
        self.episode += 1

    # ------------------------------------------------------------------ learning
    def _critic_in(self, o1, o2, a1, i1, a2, i2):
        return torch.cat([o1, o2, a1[..., None], F.one_hot(i1.long(), 2).float() if i1.dim() == a1.dim() else i1,
                          a2[..., None], F.one_hot(i2.long(), 2).float() if i2.dim() == a2.dim() else i2], -1)

    def update(self):
        cfg, L = self.cfg, self.cfg.seq_len
        B = self.replay.sample(cfg.batch, L)
        B = {k: v.to(self.dev) for k, v in B.items()}
        o1, o2 = B["o1"], B["o2"]                       # (B, L+1, d)
        with torch.no_grad():
            ta1, tl1, _ = self.actors_t[0](o1)
            ta2, tl2, _ = self.actors_t[1](o2)
            ti1 = F.one_hot(tl1.argmax(-1), 2).float()
            ti2 = F.one_hot(tl2.argmax(-1), 2).float()
        losses = {}
        for i in range(2):
            with torch.no_grad():
                xin = self._critic_in(o1[:, 1:], o2[:, 1:], ta1[:, 1:], ti1[:, 1:], ta2[:, 1:], ti2[:, 1:])
                y = B[f"r{i+1}"] + cfg.gamma * (1 - B["d"]) * self.critics_t[i](xin)
            q = self.critics[i](self._critic_in(o1[:, :-1], o2[:, :-1], B["a1"], B["i1"], B["a2"], B["i2"]))
            lc = F.mse_loss(q, y)
            self.opt_c[i].zero_grad(); lc.backward()
            nn.utils.clip_grad_norm_(self.critics[i].parameters(), 1.0); self.opt_c[i].step()
            # actor (Eq. 30): maximise Q, minus credibility-weighted guidance loss
            a, logits, _ = self.actors[i](o1[:, :-1] if i == 0 else o2[:, :-1])
            iota = F.gumbel_softmax(logits, tau=self.gtemp(), hard=True)
            if i == 0:
                xin = self._critic_in(o1[:, :-1], o2[:, :-1], a, iota, B["a2"], B["i2"])
            else:
                xin = self._critic_in(o1[:, :-1], o2[:, :-1], B["a1"], B["i1"], a, iota)
            guide = (B[f"c{i+1}"] * (a - B[f"g{i+1}"]) ** 2).mean()
            la = -self.critics[i](xin).mean() + cfg.lambda_g * guide
            self.opt_a[i].zero_grad(); la.backward()
            nn.utils.clip_grad_norm_(self.actors[i].parameters(), 1.0); self.opt_a[i].step()
            losses[f"critic{i+1}"] = float(lc.item()); losses[f"actor{i+1}"] = float(la.item())
        for net, tgt in list(zip(self.actors, self.actors_t)) + list(zip(self.critics, self.critics_t)):
            for p, pt in zip(net.parameters(), tgt.parameters()):
                pt.data.mul_(1 - cfg.tau).add_(cfg.tau * p.data)
        self.last_losses = losses

    # ------------------------------------------------------------------ io
    def save(self, path):
        torch.save({"actors": [a.state_dict() for a in self.actors],
                    "critics": [c.state_dict() for c in self.critics]}, path)

    def load(self, path):
        d = torch.load(path, map_location=self.dev)
        for a, s in zip(self.actors, d["actors"]):
            a.load_state_dict(s)
        for c, s in zip(self.critics, d["critics"]):
            c.load_state_dict(s)
