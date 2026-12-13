"""Data sources -- the *typed* entry points for data into an algorithm graph.

A source's provenance propagates through every signal derived from it, which is
what lets the compiler reject (say) replay-buffer data feeding an on-policy
objective. Off-policy data comes from a :class:`ReplayBuffer` via
:class:`ReplaySample`; on-policy data comes from a :class:`RolloutBuffer` (with
GAE) via :class:`RolloutSample`.
"""

from __future__ import annotations

import numpy as np
import torch

from .exceptions import DynamiqConfigError
from .signal import Boundary, Context, DataField, Provenance


class Source:
    """Base for data sources. Exposes named fields as typed Signals and knows
    how to materialize a concrete batch each update.

    ``boundaries`` declares the episode-boundary semantics of sequence-derived
    fields (e.g. GAE advantages); unlisted fields are single-step data and are
    ``Boundary.AGNOSTIC``."""

    provenance: Provenance

    def __init__(self, key: str, fields: tuple[str, ...],
                 boundaries: dict[str, Boundary] | None = None) -> None:
        self._key = key
        self._fields = fields
        boundaries = boundaries or {}
        for field in fields:
            df = DataField(
                key=f"{key}/{field}",
                field=field,
                provenance=self.provenance,
                boundary=boundaries.get(field, Boundary.AGNOSTIC),
            )
            df.source = self  # lets the compiler discover sources from the graph
            setattr(self, field, df)

    def materialize(self, device: torch.device) -> Context:  # pragma: no cover
        raise NotImplementedError


# --------------------------------------------------------------------------
# Off-policy: replay buffer
# --------------------------------------------------------------------------
class ReplayBuffer:
    """A simple ring buffer of transitions for off-policy learning."""

    def __init__(self, capacity: int, obs_dim: int) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.action = np.zeros((capacity,), dtype=np.int64)
        self.reward = np.zeros((capacity,), dtype=np.float32)
        self.done = np.zeros((capacity,), dtype=np.float32)
        self._idx = 0
        self._full = False

    def add(self, obs, action, reward, next_obs, done) -> None:
        i = self._idx
        self.obs[i] = obs
        self.next_obs[i] = next_obs
        self.action[i] = action
        self.reward[i] = reward
        self.done[i] = float(done)
        self._idx = (i + 1) % self.capacity
        self._full = self._full or self._idx == 0

    def __len__(self) -> int:
        return self.capacity if self._full else self._idx

    def sample(self, n: int, device: torch.device) -> dict[str, torch.Tensor]:
        idx = np.random.randint(0, len(self), size=n)
        t = lambda a: torch.as_tensor(a[idx], device=device)
        return {
            "obs": t(self.obs),
            "action": t(self.action),
            "reward": t(self.reward),
            "next_obs": t(self.next_obs),
            "done": t(self.done),
        }


class ContinuousReplayBuffer:
    """A ring buffer for continuous-action transitions (float actions)."""

    def __init__(self, capacity: int, obs_dim: int, action_dim: int) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.action = np.zeros((capacity, action_dim), dtype=np.float32)
        self.reward = np.zeros((capacity,), dtype=np.float32)
        self.done = np.zeros((capacity,), dtype=np.float32)
        self._idx = 0
        self._full = False

    def add(self, obs, action, reward, next_obs, done) -> None:
        i = self._idx
        self.obs[i] = obs
        self.next_obs[i] = next_obs
        self.action[i] = action
        self.reward[i] = reward
        self.done[i] = float(done)
        self._idx = (i + 1) % self.capacity
        self._full = self._full or self._idx == 0

    def __len__(self) -> int:
        return self.capacity if self._full else self._idx

    def sample(self, n: int, device: torch.device) -> dict[str, torch.Tensor]:
        idx = np.random.randint(0, len(self), size=n)
        t = lambda a: torch.as_tensor(a[idx], device=device)
        return {
            "obs": t(self.obs),
            "action": t(self.action),
            "reward": t(self.reward),
            "next_obs": t(self.next_obs),
            "done": t(self.done),
        }


class ContinuousReplaySample(Source):
    """Sample ``n`` transitions from a continuous replay buffer. Provenance: OFF_POLICY."""

    provenance = Provenance.OFF_POLICY
    _counter = 0

    def __init__(self, buffer: ContinuousReplayBuffer, n: int) -> None:
        ContinuousReplaySample._counter += 1
        super().__init__(
            key=f"cont_replay{ContinuousReplaySample._counter}",
            fields=("obs", "action", "reward", "next_obs", "done"),
        )
        self.buffer = buffer
        self.n = n

    def materialize(self, device: torch.device) -> Context:
        batch = self.buffer.sample(self.n, device)
        return {f"{self._key}/{k}": v for k, v in batch.items()}


class ReplaySample(Source):
    """Sample ``n`` transitions from a replay buffer. Provenance: OFF_POLICY."""

    provenance = Provenance.OFF_POLICY
    _counter = 0

    def __init__(self, buffer: ReplayBuffer, n: int) -> None:
        ReplaySample._counter += 1
        super().__init__(
            key=f"replay{ReplaySample._counter}",
            fields=("obs", "action", "reward", "next_obs", "done"),
        )
        self.buffer = buffer
        self.n = n

    def materialize(self, device: torch.device) -> Context:
        batch = self.buffer.sample(self.n, device)
        return {f"{self._key}/{k}": v for k, v in batch.items()}


# --------------------------------------------------------------------------
# On-policy: rollout buffer with GAE
# --------------------------------------------------------------------------
class RolloutBuffer:
    """Fixed-horizon storage of on-policy transitions, with GAE advantage /
    return computation. Filled fresh each policy iteration, then cleared.

    A rollout usually spans several episodes, so GAE must know where each one
    ended -- and *why*. ``time_limits`` sets that contract:

    * ``"bootstrap"`` (default): ``add`` must be told ``truncated=`` on every
      step, plus ``final_value=V(final_obs)`` when an episode is cut off by a
      time limit. GAE stops at every episode end and bootstraps truncations.
      Advantages/returns are typed ``Boundary.RESPECTED``.
    * ``"ignore"``: the collector only reports terminations (e.g. it resets on
      time limits without telling the buffer), so GAE chains across those
      resets. Advantages/returns are typed ``Boundary.CROSSES`` and the
      compiler rejects any objective built on them.
    """

    _TIME_LIMITS = ("bootstrap", "ignore")

    def __init__(self, capacity: int, obs_dim: int, time_limits: str = "bootstrap") -> None:
        if time_limits not in self._TIME_LIMITS:
            raise DynamiqConfigError(
                f"RolloutBuffer time_limits must be one of {self._TIME_LIMITS}; "
                f"got {time_limits!r}."
            )
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.time_limits = time_limits
        self.reset_storage()

    @property
    def boundary(self) -> Boundary:
        """Static episode-boundary type of this buffer's GAE outputs."""
        return Boundary.RESPECTED if self.time_limits == "bootstrap" else Boundary.CROSSES

    def reset_storage(self) -> None:
        c, d = self.capacity, self.obs_dim
        self.obs = np.zeros((c, d), dtype=np.float32)
        self.action = np.zeros((c,), dtype=np.int64)
        self.reward = np.zeros((c,), dtype=np.float32)
        self.terminated = np.zeros((c,), dtype=np.float32)
        self.truncated = np.zeros((c,), dtype=np.float32)
        self.final_value = np.zeros((c,), dtype=np.float32)  # V(final_obs) at truncations
        self.value = np.zeros((c,), dtype=np.float32)
        self.log_prob = np.zeros((c,), dtype=np.float32)
        self.advantage = np.zeros((c,), dtype=np.float32)
        self.return_ = np.zeros((c,), dtype=np.float32)
        self._n = 0

    def add(self, obs, action, reward, terminated, value, log_prob, *,
            truncated: bool | None = None, final_value: float | None = None) -> None:
        """Store one step. ``terminated`` is a true MDP termination (no
        bootstrap). In ``time_limits="bootstrap"`` mode ``truncated`` is
        required, and a truncated step also needs ``final_value``, the value
        of the observation the episode was cut off at (not the reset obs)."""
        if self.time_limits == "bootstrap":
            if truncated is None:
                raise DynamiqConfigError(
                    "RolloutBuffer.add() needs `truncated=` on every step: without it "
                    "GAE cannot tell a time-limit reset from a continuing episode and "
                    "chains advantages across episodes. Pass the env's `truncated` flag "
                    "(or build the buffer with time_limits=\"ignore\" to opt out, "
                    "which the compiler will reject)."
                )
            if truncated and not terminated and final_value is None:
                raise DynamiqConfigError(
                    "A truncated step needs `final_value=V(final_obs)` so GAE can "
                    "bootstrap the cut-off episode. Use the observation returned by "
                    "env.step(), before env.reset()."
                )
        elif truncated is not None or final_value is not None:
            raise DynamiqConfigError(
                'RolloutBuffer(time_limits="ignore") does not track truncation; '
                'use time_limits="bootstrap" to pass `truncated=` / `final_value=`.'
            )
        i = self._n
        self.obs[i] = obs
        self.action[i] = action
        self.reward[i] = reward
        self.terminated[i] = float(terminated)
        self.truncated[i] = float(bool(truncated) and not terminated)
        self.final_value[i] = 0.0 if final_value is None else final_value
        self.value[i] = value
        self.log_prob[i] = log_prob
        self._n += 1

    def full(self) -> bool:
        return self._n >= self.capacity

    def __len__(self) -> int:
        return self._n

    def compute_gae(self, last_value: float, gamma: float, lam: float) -> None:
        """Generalized Advantage Estimation over the stored rollout.

        ``last_value`` is V(obs) after the final stored step. At a truncated
        step the TD error bootstraps from ``final_value`` (the cut-off obs) and
        the advantage recursion stops, so nothing leaks in from the next
        episode; at a termination it neither bootstraps nor continues."""
        n = self._n
        adv = 0.0
        for t in reversed(range(n)):
            if self.truncated[t]:
                next_value = self.final_value[t]
            elif t == n - 1:
                next_value = last_value
            else:
                next_value = self.value[t + 1]
            not_terminal = 1.0 - self.terminated[t]
            episode_continues = not_terminal * (1.0 - self.truncated[t])
            delta = self.reward[t] + gamma * next_value * not_terminal - self.value[t]
            adv = delta + gamma * lam * episode_continues * adv
            self.advantage[t] = adv
            self.return_[t] = adv + self.value[t]

    def sample(self, n: int, device: torch.device) -> dict[str, torch.Tensor]:
        idx = np.random.randint(0, self._n, size=n)
        adv = self.advantage[idx]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)  # per-minibatch normalization
        t = lambda a: torch.as_tensor(a, device=device)
        return {
            "obs": t(self.obs[idx]),
            "action": t(self.action[idx]),
            "advantage": t(adv.astype(np.float32)),
            "return_": t(self.return_[idx]),
            "old_log_prob": t(self.log_prob[idx]),
        }


class RolloutSample(Source):
    """Sample a minibatch from an on-policy rollout. Provenance: ON_POLICY."""

    provenance = Provenance.ON_POLICY
    _counter = 0

    def __init__(self, buffer: RolloutBuffer, n: int) -> None:
        RolloutSample._counter += 1
        super().__init__(
            key=f"rollout{RolloutSample._counter}",
            fields=("obs", "action", "advantage", "return_", "old_log_prob"),
            boundaries={"advantage": buffer.boundary, "return_": buffer.boundary},
        )
        self.buffer = buffer
        self.n = n

    def materialize(self, device: torch.device) -> Context:
        batch = self.buffer.sample(self.n, device)
        return {f"{self._key}/{k}": v for k, v in batch.items()}
