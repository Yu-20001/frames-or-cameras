from copy import deepcopy
from math import sqrt

import pytest

from experiments.g0.g0 import scale_adam


class FakeOptimizer:
    def __init__(self, state):
        self.load_state_dict(state)

    def state_dict(self):
        return {"param_groups": deepcopy(self.param_groups)}

    def load_state_dict(self, state):
        self.param_groups = deepcopy(state["param_groups"])


@pytest.mark.parametrize("rule", ["g", "e"])
def test_scale_adam_uses_frame_zero_settings_after_reload(rule):
    batch = 8
    base = {"lr": 0.002, "betas": (0.9, 0.999), "eps": 1e-8}
    frame_zero = {"param_groups": [base]}
    first = FakeOptimizer(frame_zero)
    scale_adam(first, frame_zero["param_groups"], batch, rule)

    second = FakeOptimizer(first.state_dict())
    scale_adam(second, frame_zero["param_groups"], batch, rule)

    expected_lr = base["lr"] * sqrt(batch)
    if rule == "g":
        expected_betas = tuple(1 - batch * (1 - beta) for beta in base["betas"])
        expected_eps = base["eps"] / sqrt(batch)
    else:
        expected_betas = tuple(beta ** batch for beta in base["betas"])
        expected_eps = base["eps"]

    assert second.param_groups == first.param_groups
    actual = first.param_groups[0]
    assert actual["lr"] == pytest.approx(expected_lr)
    assert actual["betas"] == pytest.approx(expected_betas)
    assert actual["eps"] == pytest.approx(expected_eps, abs=0)
