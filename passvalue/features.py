"""Geometry of each passing option, for the boosted-tree baseline and the value model."""
from __future__ import annotations

import numpy as np
import pandas as pd

GOAL = np.array([120.0, 40.0])


def goal_view(xy):
    """Distance to goal and the angle the goal mouth subtends."""
    dx = np.maximum(120.0 - xy[..., 0], 0.1)
    a = np.arctan2(44.0 - xy[..., 1], dx) - np.arctan2(36.0 - xy[..., 1], dx)
    return np.hypot(120.0 - xy[..., 0], 40.0 - xy[..., 1]), np.abs(a)


def option_features(passes: pd.DataFrame, players: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Features for every (pass, teammate) pair. Returns (N x 22 x F array, N x 22 validity mask, names)."""
    ball = passes[["x", "y"]].to_numpy(np.float32)[:, None, :]
    xy, mate = players[..., :2], players[..., 2] == 1
    rival = players[..., 2] == 0
    rel = xy - ball
    dist = np.hypot(rel[..., 0], rel[..., 1])
    big = 99.0

    # opponents (axis 2) relative to each option (axis 1)
    def nearest(a, b):
        d = np.hypot(a[:, :, None, 0] - b[:, None, :, 0], a[:, :, None, 1] - b[:, None, :, 1])
        return np.where(rival[:, None, :], d, big)

    to_receiver = nearest(xy, xy)
    unit = rel / np.maximum(dist, 0.1)[..., None]
    along = np.einsum("nic,njc->nij", unit, np.nan_to_num(rel))
    across = np.abs(-unit[..., 1:2] * np.nan_to_num(rel)[:, None, :, 0] + unit[..., 0:1] * np.nan_to_num(rel)[:, None, :, 1])
    in_lane = rival[:, None, :] & (along > 0) & (along < dist[..., None])
    lane = np.where(in_lane, across, big)
    lane_angle = np.where(in_lane, across / np.maximum(along, 1.0), big)
    goal_side = (rival[:, None, :] & (xy[:, None, :, 0] > xy[:, :, None, 0])).sum(-1)
    passer_gap = np.where(rival, dist, big).min(1)
    order = np.where(mate, dist, big).argsort(1).argsort(1)
    gd, ga = goal_view(xy)
    gd0, _ = goal_view(ball[:, 0])
    n = players.shape[1]
    wide = lambda v: np.repeat(np.asarray(v, dtype=np.float32)[:, None], n, 1)
    cols = {
        "distance": dist, "forward": rel[..., 0], "sideways": np.abs(rel[..., 1]), "x": xy[..., 0],
        "y_from_centre": np.abs(xy[..., 1] - 40), "goal_distance": gd, "goal_angle": ga, "goal_gain": gd0[:, None] - gd,
        "defender_1": to_receiver.min(2), "defender_2": np.sort(to_receiver, 2)[:, :, 1],
        "lane_gap": lane.min(2), "lane_angle": lane_angle.min(2),
        "lane_count": (lane_angle < 0.15).sum(2), "goal_side_defenders": goal_side, "distance_rank": order,
        "is_keeper": players[..., 3], "passer_gap": wide(passer_gap), "passer_x": wide(passes.x),
        "pressure": wide(passes.pressure), "header": wide(passes.header), "options": wide(mate.sum(1))}
    return np.stack([np.asarray(v, dtype=np.float32) for v in cols.values()], -1), mate, list(cols)


VALUE_COLUMNS = ["x", "y_from_centre", "goal_distance", "goal_angle", "defender_1", "defender_2", "goal_side_defenders"]
