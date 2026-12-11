"""验证角色边界、边际换算与真实预测的可见时点。"""
import numpy as np
import pandas as pd

from experiments.round30_ensemble import fit
from experiments.round30_gp import predict
from experiments.round30_hierarchy import conditional, readout
from experiments.round30_lexical import role_indices
from experiments.round30_personal import local


def test_lexical_roles_only_see_earlier_members_of_same_dialogue() -> None:
    frame = pd.DataFrame({"Dialogue_ID": [1, 1, 1, 1, 2], "Speaker": ["a", "b", "a", "a", "a"]})
    own, other = role_indices(frame)
    np.testing.assert_array_equal(own, [[5, 5], [5, 5], [0, 5], [2, 0], [5, 5]])
    np.testing.assert_array_equal(other, [5, 0, 1, 1, 5])


def test_auxiliary_label_marginals_are_normalized_with_train_prior() -> None:
    prior = np.array([.3, .45, .25])
    matrix = conditional(np.array([2, 2, 0]), np.array([0, 0, 1]), 3, prior)
    np.testing.assert_allclose(matrix.sum(1), 1)
    np.testing.assert_allclose(matrix[-1], prior)
    current = np.array([[1., 2., 3.]])
    features = readout((current, np.zeros((1, 3)), np.zeros((1, 3))), (matrix, matrix), prior)
    np.testing.assert_allclose(features[0], [[-1., 0., 1.]])


def test_gp_ignores_unobserved_days_and_measurement_counts() -> None:
    day = np.array([0, 1, 2, 7, 8])
    initial = np.array([.3, .4, .32, .7, .65])
    count = np.array([2, 2, 1, 4, 4])
    origin = np.array([2, 8])
    out = predict(day, initial, count, origin, True)
    altered = predict(day, np.r_[initial[:3], .18, .26], np.r_[count[:3], 1, 2], origin, True)
    np.testing.assert_allclose(out[0], altered[0])
    assert not np.allclose(out[-1], altered[-1])


def test_personal_slopes_wait_until_prior_targets_have_matured() -> None:
    dates = np.array([0, 1, 2, 3, 9])
    targets = dates + 3
    x = np.column_stack((np.ones(5), np.linspace(-1, 1, 5)))
    prior = np.full(5, .5)
    a = local(dates, targets, x, np.array([.8, .8, .75, .9, .1]), prior, ("slope", 6.))
    b = local(dates, targets, x, np.array([.3, .1, .2, .25, .9]), prior, ("slope", 6.))
    np.testing.assert_array_equal(a[:4], b[:4])
    assert abs(a[-1] - b[-1]) > .05


def test_ensemble_never_leaves_convex_expert_envelope() -> None:
    x = np.array([[.2, .3, .4, .5, .6, .7], [.3, .34, .45, .61, .55, .6], [.4, .1, .2, .3, .41, .32]])
    w = fit(x, np.array([.32, .62, .28]), np.array(["p", "q", "p"]), .05)
    np.testing.assert_allclose(w.sum(), 1)
    assert (w >= 0).all()
    assert ((x @ w >= x.min(axis=1)) & (x @ w <= x.max(axis=1))).all()
