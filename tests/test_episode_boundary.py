"""Regression tests for the GAE time-limit truncation bug and the episode-boundary
type that guards against it.

The bug: a rollout holds several episodes. When an episode is cut off by a time
limit, the env resets, and a collector that reports only ``terminated`` lets
GAE bootstrap the cut-off step from V(reset obs of the *next* episode) and keep
accumulating advantages across the reset. Nothing crashes; the advantages are
just wrong.
"""

import numpy as np
import pytest

import dynamiq as dq
from dynamiq import Boundary, DynamiqConfigError, DynamiqTypeError

GAMMA, LAM = 0.9, 0.8
OBS = np.zeros(4, np.float32)


def _two_episodes(buf: dq.RolloutBuffer, cutoff: dict, ongoing: dict) -> None:
    """Episode A (2 steps, cut off by a time limit), then episode B, whose
    first state has a huge value that must not leak into A. ``cutoff`` /
    ``ongoing`` are the truncation kwargs passed to ``add`` for each step."""
    buf.add(OBS, 0, 1.0, False, 0.5, -0.69, **ongoing)
    buf.add(OBS, 0, 1.0, False, 0.6, -0.69, **cutoff)
    buf.add(OBS, 0, 0.0, False, 100.0, -0.69, **ongoing)
    buf.compute_gae(last_value=0.0, gamma=GAMMA, lam=LAM)


def test_gae_bootstraps_truncation_from_final_obs_and_stops():
    buf = dq.RolloutBuffer(capacity=8, obs_dim=4)
    _two_episodes(buf, cutoff={"truncated": True, "final_value": 2.0}, ongoing={"truncated": False})

    # Truncated step: bootstrap from V(final obs) = 2.0, no recursion past it.
    assert buf.advantage[1] == pytest.approx(1.0 + GAMMA * 2.0 - 0.6)  # 2.2
    # Step before it chains normally within episode A.
    delta0 = 1.0 + GAMMA * 0.6 - 0.5
    assert buf.advantage[0] == pytest.approx(delta0 + GAMMA * LAM * 2.2)
    # Episode B is unaffected by A.
    assert buf.advantage[2] == pytest.approx(-100.0)
    assert buf.return_[1] == pytest.approx(2.2 + 0.6)


def test_unhandled_truncation_leaks_next_episode_value():
    """Documents the pre-fix behaviour, which time_limits="ignore" reproduces:
    the cut-off step bootstraps from episode B's V=100."""
    buf = dq.RolloutBuffer(capacity=8, obs_dim=4, time_limits="ignore")
    _two_episodes(buf, cutoff={}, ongoing={})  # collector never reports truncation
    leaked = (1.0 + GAMMA * 100.0 - 0.6) + GAMMA * LAM * (-100.0)
    assert buf.advantage[1] == pytest.approx(leaked)  # 18.4, not 2.2


def test_termination_neither_bootstraps_nor_continues():
    buf = dq.RolloutBuffer(capacity=8, obs_dim=4)
    buf.add(OBS, 0, 1.0, True, 0.6, -0.69, truncated=False)
    buf.add(OBS, 0, 0.0, False, 100.0, -0.69, truncated=False)
    buf.compute_gae(last_value=0.0, gamma=GAMMA, lam=LAM)
    assert buf.advantage[0] == pytest.approx(1.0 - 0.6)


def test_terminated_and_truncated_counts_as_terminal():
    """Gymnasium can report both; termination wins and needs no final_value."""
    buf = dq.RolloutBuffer(capacity=8, obs_dim=4)
    buf.add(OBS, 0, 1.0, True, 0.6, -0.69, truncated=True)
    buf.compute_gae(last_value=50.0, gamma=GAMMA, lam=LAM)
    assert buf.advantage[0] == pytest.approx(1.0 - 0.6)


def test_add_requires_truncation_info():
    buf = dq.RolloutBuffer(capacity=8, obs_dim=4)
    with pytest.raises(DynamiqConfigError, match="truncated="):
        buf.add(OBS, 0, 1.0, False, 0.5, -0.69)
    with pytest.raises(DynamiqConfigError, match="final_value"):
        buf.add(OBS, 0, 1.0, False, 0.5, -0.69, truncated=True)


def test_ignore_mode_rejects_truncation_args():
    buf = dq.RolloutBuffer(capacity=8, obs_dim=4, time_limits="ignore")
    with pytest.raises(DynamiqConfigError, match="does not track truncation"):
        buf.add(OBS, 0, 1.0, False, 0.5, -0.69, truncated=False)


def test_unknown_time_limits_mode_is_rejected():
    with pytest.raises(DynamiqConfigError, match="time_limits"):
        dq.RolloutBuffer(capacity=8, obs_dim=4, time_limits="bootstrapp")


# --------------------------------------------------------------------------
# The episode-boundary type
# --------------------------------------------------------------------------
def _ppo(buf: dq.RolloutBuffer):
    pi = dq.PolicyNetwork("pi", 4, 2)
    vf = dq.ValueNetwork("vf", 4)
    b = dq.RolloutSample(buf, n=8)
    dist = dq.Categorical(pi(b.obs))
    policy = dq.loss.ppo_clip(dist.log_prob(b.action), b.old_log_prob, b.advantage)
    value = dq.loss.mse(vf(b.obs).squeeze(-1), b.return_, weight=0.5)
    return b, [policy, value]


def test_boundary_types_propagate_from_sources():
    b, _ = _ppo(dq.RolloutBuffer(capacity=8, obs_dim=4))
    assert b.advantage.boundary is Boundary.RESPECTED
    assert b.obs.boundary is Boundary.AGNOSTIC
    assert (2.0 * b.advantage + 1.0).boundary is Boundary.RESPECTED

    leaky, _ = _ppo(dq.RolloutBuffer(capacity=8, obs_dim=4, time_limits="ignore"))
    # CROSSES is absorbing: one leaky input taints everything built on it.
    assert (leaky.advantage + b.advantage).boundary is Boundary.CROSSES


def test_boundary_respecting_ppo_compiles():
    _, losses = _ppo(dq.RolloutBuffer(capacity=8, obs_dim=4))
    dq.compile(losses, opt=dq.Adam(1e-3), device="cpu")
    assert dq.verify(losses) == []


def test_cross_episode_advantage_is_a_compile_error():
    _, losses = _ppo(dq.RolloutBuffer(capacity=8, obs_dim=4, time_limits="ignore"))
    with pytest.raises(DynamiqTypeError, match="episode boundaries"):
        dq.compile(losses, opt=dq.Adam(1e-3), device="cpu")


def test_cross_episode_return_in_value_loss_is_a_compile_error():
    _, losses = _ppo(dq.RolloutBuffer(capacity=8, obs_dim=4, time_limits="ignore"))
    with pytest.raises(DynamiqTypeError, match="return_"):
        dq.compile(losses[1], opt=dq.Adam(1e-3), device="cpu")


def test_verify_reports_cross_episode_source_once_per_field():
    _, losses = _ppo(dq.RolloutBuffer(capacity=8, obs_dim=4, time_limits="ignore"))
    errors = [f for f in dq.verify(losses) if "episode boundaries" in f.message]
    assert sorted(f.message.split("`")[1] for f in errors) == ["advantage", "return_"]
