"""A small transformer over the players in one freeze frame.

Every player is a token, so the network does not care about their order or number. Two heads read each
teammate's token: how likely the passer is to choose them, and how likely the pass is to arrive.

Whether a lane is blocked depends on three players at once (passer, receiver, defender), which plain
attention is slow to discover. Each attention head therefore gets a learned bias computed from the
geometry of the pair: their separation, and where one sits relative to the other's passing lane.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def tokens(passes, players):
    """(N x 23 x 8 features, N x 23 x 2 positions, N x 23 present, N x 22 teammate) as tensors. Token 0 passes."""
    ball = passes[["x", "y"]].to_numpy(np.float32)
    xy = np.concatenate([ball[:, None], players[..., :2]], 1)
    present = ~np.isnan(xy[..., 0])
    xy = np.nan_to_num(xy)
    mate = np.nan_to_num(players[..., 2]) == 1
    role = np.zeros((*xy.shape[:2], 6), np.float32)
    role[:, 0, 0] = 1
    role[:, 1:, 1], role[:, 1:, 2] = mate, present[:, 1:] & ~mate
    role[:, 1:, 3] = np.nan_to_num(players[..., 3])
    role[:, 0, 4], role[:, 0, 5] = passes.pressure, passes.header
    feats = np.concatenate([xy / np.array([120, 80]) - 0.5, role], -1).astype(np.float32)
    return tuple(torch.from_numpy(a) for a in (feats, xy.astype(np.float32), present, mate))


def pair_geometry(xy):
    """B x T x T x 5. Row i, column j: how player j sits relative to player i and to the lane passer -> i."""
    rel = xy[:, None, :] - xy[:, :, None]
    ball = xy[:, :1]
    lane = xy - ball
    length = lane.norm(dim=-1).clamp(min=0.5)
    unit = lane / length[..., None]
    j = (xy - ball)[:, None]
    along = (unit[:, :, None] * j).sum(-1)
    across = (unit[:, :, None, 0] * j[..., 1] - unit[:, :, None, 1] * j[..., 0]).abs()
    return torch.stack([rel[..., 0] / 40, rel[..., 1].abs() / 40, torch.exp(-rel.norm(dim=-1) / 6),
                        (along / length[..., None]).clamp(-1, 2), torch.exp(-across / (1 + 0.1 * along.clamp(min=0)))], -1)


class Block(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h, self.qkv, self.out = heads, nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.bias = nn.Sequential(nn.Linear(5, 16), nn.GELU(), nn.Linear(16, heads))
        self.n1, self.n2, self.drop = nn.LayerNorm(d), nn.LayerNorm(d), nn.Dropout(dropout)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))

    def forward(self, x, geometry, present):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        mask = self.bias(geometry).permute(0, 3, 1, 2).masked_fill(~present[:, None, None, :], float("-inf"))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(B, T, D)))
        return x + self.drop(self.mlp(self.n2(x)))


class PassNet(nn.Module):
    def __init__(self, d=64, heads=4, layers=3, dropout=0.1):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(8, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(Block(d, heads, dropout) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, 2)

    def forward(self, feats, xy, present, mate):
        g, x = pair_geometry(xy), self.embed(feats)
        for block in self.blocks:
            x = block(x, g, present)
        choose, arrive = self.head(self.norm(x[:, 1:])).unbind(-1)
        return choose.masked_fill(~mate, float("-inf")), arrive


def mirror(feats, xy):
    """Reflect the pitch left to right. Football has no preferred side."""
    feats, xy = feats.clone(), xy.clone()
    feats[..., 1] *= -1
    xy[..., 1] = 80 - xy[..., 1]
    return feats, xy


def train(data, target, complete, train_idx, val_idx, epochs=14, batch=512, lr=2e-3, seed=0, log=print):
    torch.manual_seed(seed)
    model = PassNet()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    target, complete = torch.as_tensor(target), torch.as_tensor(complete, dtype=torch.float32)
    train_idx, val_idx = torch.as_tensor(train_idx), torch.as_tensor(val_idx)
    steps = epochs * (len(train_idx) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.15)
    best = (float("inf"), None)
    for epoch in range(epochs):
        model.train()
        perm = train_idx[torch.randperm(len(train_idx))]
        for k in range(len(train_idx) // batch):
            i = perm[k * batch:(k + 1) * batch]
            feats, xy, present, mate = (a[i] for a in data)
            if torch.rand(()) < 0.5:
                feats, xy = mirror(feats, xy)
            choose, arrive = model(feats, xy, present, mate)
            loss = F.cross_entropy(choose, target[i]) + F.binary_cross_entropy_with_logits(
                arrive.gather(1, target[i][:, None])[:, 0], complete[i])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        p_choose, p_arrive = predict(model, [a[val_idx] for a in data])
        t, c = target[val_idx].numpy(), complete[val_idx].numpy()
        row = np.arange(len(t))
        ll_choose = -np.log(p_choose[row, t] + 1e-9).mean()
        q = p_arrive[row, t].clip(1e-6, 1 - 1e-6)
        ll_arrive = -(c * np.log(q) + (1 - c) * np.log(1 - q)).mean()
        log(f"epoch {epoch + 1:2d}  choice log loss {ll_choose:.4f}  completion log loss {ll_arrive:.4f}")
        if ll_choose + ll_arrive < best[0]:
            best = (ll_choose + ll_arrive, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[1])
    return model


@torch.no_grad()
def predict(model, data, batch=4096):
    """(choice probabilities, completion probabilities), both N x 22."""
    model.eval()
    out = [model(*(a[k:k + batch] for a in data)) for k in range(0, len(data[0]), batch)]
    return (torch.cat([F.softmax(c, 1) for c, _ in out]).numpy(), torch.cat([torch.sigmoid(a) for _, a in out]).numpy())
