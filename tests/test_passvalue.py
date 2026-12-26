import numpy as np
import pandas as pd
import pytest
import torch

from passvalue.evaluate import calibration_error, choice_scores, split_half
from passvalue.extract import future_xg, intended_target
from passvalue.features import goal_view, option_features
from passvalue.net import PassNet, mirror, pair_geometry, tokens
from passvalue.value import expected_value


def frame(mates, rivals, ball=(60.0, 40.0)):
    a = np.full((1, 22, 4), np.nan, np.float32)
    for k, (x, y) in enumerate(mates):
        a[0, k] = x, y, 1, 0
    for k, (x, y) in enumerate(rivals, len(mates)):
        a[0, k] = x, y, 0, 0
    return pd.DataFrame({"x": [ball[0]], "y": [ball[1]], "pressure": [False], "header": [False]}), a


def test_completed_pass_goes_to_the_nearest_teammate():
    mates = np.array([[70.0, 40], [80, 60]])
    assert intended_target(np.array([60.0, 40]), np.array([79.0, 58]), mates, True)[0] == 1


def test_intercepted_pass_is_traced_along_its_line():
    mates = np.array([[62.0, 50], [90, 40], [40, 40]])  # near but off line; on line; behind
    assert intended_target(np.array([60.0, 40]), np.array([72.0, 40]), mates, False)[0] == 1


def test_future_xg_is_signed_and_windowed():
    shots = [(1, 10.0, "A", 0.3), (1, 12.0, "B", 0.1), (1, 40.0, "A", 0.9), (2, 10.0, "A", 0.5)]
    assert future_xg(shots, 1, 5.0, "A") == pytest.approx(0.2)
    assert future_xg(shots, 1, 5.0, "B") == pytest.approx(-0.2)


def test_goal_angle_shrinks_with_distance():
    _, a = goal_view(np.array([[108.0, 40], [80, 40]]))
    assert a[0] > a[1]


def test_lane_gap_sees_a_defender_in_the_way():
    passes, a = frame([(80, 40), (60, 60)], [(70, 41), (100, 10)])
    X, mask, names = option_features(passes, a)
    lane = X[0, :, names.index("lane_gap")]
    assert mask[0].sum() == 2
    assert lane[0] == pytest.approx(1.0) and lane[1] == pytest.approx(10.0)


def test_network_ignores_player_order():
    torch.manual_seed(0)
    net = PassNet().eval()
    mates, rivals = [(80, 40), (60, 60), (70, 20)], [(70, 41), (100, 10)]
    p, a = frame(mates, rivals)
    p2, b = frame(mates[::-1], rivals[::-1])
    with torch.no_grad():
        (c1, r1), (c2, r2) = net(*tokens(p, a)), net(*tokens(p2, b))
    assert torch.allclose(c1[0, :3], c2[0, :3].flip(0), atol=1e-4)
    assert torch.allclose(r1[0, :3], r2[0, :3].flip(0), atol=1e-4)


def test_absent_players_cannot_influence_the_output():
    torch.manual_seed(0)
    net = PassNet().eval()
    feats, xy, present, mate = tokens(*frame([(80, 40), (60, 60)], [(70, 41), (90, 30)]))
    with torch.no_grad():
        before = net(feats, xy, present, mate)[1][0, :2]
        feats, xy = feats.clone(), xy.clone()
        feats[0, 10:], xy[0, 10:] = 5.0, 33.0
        after = net(feats, xy, present, mate)[1][0, :2]
    assert torch.allclose(before, after, atol=1e-5)


def test_mirror_preserves_geometry():
    feats, xy, *_ = tokens(*frame([(80, 30), (60, 60)], [(70, 41), (90, 30)]))
    _, m = mirror(feats, xy)
    assert torch.allclose(pair_geometry(xy)[0, :5, :5], pair_geometry(m)[0, :5, :5], atol=1e-4)


def test_choice_scores_and_expected_value():
    s = choice_scores(np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]]), np.array([0, 1]))
    assert list(s["top1"]) == [1, 0] and list(s["top3"]) == [1, 1]
    assert expected_value(0.8, 0.05, -0.05) == pytest.approx(0.03)


def test_perfect_probabilities_are_calibrated():
    rng = np.random.default_rng(0)
    q = rng.random(50000)
    assert calibration_error(q, (rng.random(50000) < q).astype(float)) < 0.015


def test_split_half_separates_skill_from_noise():
    rng = np.random.default_rng(0)
    player = pd.Series(np.repeat(np.arange(60), 200))
    skill = np.repeat(rng.normal(size=60), 200)
    noise = rng.normal(size=12000)
    assert split_half(pd.Series(skill + noise), player, 20) > 0.9
    assert abs(split_half(pd.Series(noise), player, 20)) < 0.5
