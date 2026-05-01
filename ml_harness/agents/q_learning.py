"""Tabular Q-learning agent.

Designed to work with :class:`ml_harness.env.GameEnv` but only depends
on the standard Gymnasium ``Env`` API, so it composes with other
environments too.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from ml_harness.env import GameEnv, to_hashable


@dataclass
class TrainHistory:
    """Container for per-episode training metrics."""

    episode_rewards: List[float] = field(default_factory=list)
    episode_lengths: List[int] = field(default_factory=list)
    epsilons: List[float] = field(default_factory=list)

    def moving_average(self, window: int = 50) -> List[float]:
        if not self.episode_rewards:
            return []
        window = max(1, min(window, len(self.episode_rewards)))
        rewards = np.array(self.episode_rewards, dtype=float)
        cumsum = np.cumsum(np.insert(rewards, 0, 0.0))
        ma = (cumsum[window:] - cumsum[:-window]) / window
        # Pad the start with cumulative average so output length matches.
        head = np.cumsum(rewards[:window]) / np.arange(1, window + 1)
        return np.concatenate([head, ma]).tolist()


class QLearningAgent:
    """Tabular Q-learning with epsilon-greedy exploration.

    Parameters
    ----------
    env:
        A Gymnasium environment with a ``Discrete`` action space.
    learning_rate:
        Step size alpha applied to the temporal-difference update.
    discount:
        Reward discount factor gamma in [0, 1].
    epsilon_start, epsilon_end, epsilon_decay_episodes:
        Linear epsilon schedule. ``epsilon`` decays from
        ``epsilon_start`` to ``epsilon_end`` over the first
        ``epsilon_decay_episodes`` episodes and then stays flat.
    seed:
        Optional RNG seed for reproducibility.
    """

    def __init__(
        self,
        env: GameEnv,
        learning_rate: float = 0.1,
        discount: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_episodes: int = 500,
        seed: Optional[int] = None,
    ) -> None:
        if not hasattr(env.action_space, "n"):
            raise TypeError(
                "QLearningAgent requires a Discrete action space; got "
                f"{type(env.action_space).__name__}"
            )

        self.env = env
        self.n_actions = int(env.action_space.n)
        self.learning_rate = float(learning_rate)
        self.discount = float(discount)
        self.epsilon_start = float(epsilon_start)
        self.epsilon_end = float(epsilon_end)
        self.epsilon_decay_episodes = max(1, int(epsilon_decay_episodes))
        self.epsilon = self.epsilon_start

        self.q_table: Dict[Any, np.ndarray] = defaultdict(
            lambda: np.zeros(self.n_actions, dtype=np.float64)
        )
        self._rng = random.Random(seed)
        self._np_rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Policy
    # ------------------------------------------------------------------
    def _epsilon_for(self, episode: int) -> float:
        if episode >= self.epsilon_decay_episodes:
            return self.epsilon_end
        frac = episode / self.epsilon_decay_episodes
        return self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start)

    def act(self, observation: Any, greedy: bool = False) -> int:
        """Pick an action index for ``observation``.

        With ``greedy=False`` an epsilon-greedy choice is made; with
        ``greedy=True`` the best known action is always returned.
        """
        if not greedy and self._rng.random() < self.epsilon:
            return self._rng.randrange(self.n_actions)
        q = self.q_table[to_hashable(observation)]
        max_q = q.max()
        # Random tie-break across all max-valued actions for stability.
        candidates = np.flatnonzero(q == max_q)
        return int(self._np_rng.choice(candidates))

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train(
        self,
        episodes: int = 1000,
        max_steps: int = 1000,
        seed: Optional[int] = None,
        on_episode_end: Optional[Callable[[int, float, int], None]] = None,
        verbose: bool = False,
        log_every: int = 50,
    ) -> TrainHistory:
        """Run the Q-learning loop and return per-episode metrics."""
        history = TrainHistory()

        for episode in range(episodes):
            self.epsilon = self._epsilon_for(episode)
            reset_seed = (seed + episode) if seed is not None else None
            obs, _ = self.env.reset(seed=reset_seed)
            obs_key = to_hashable(obs)

            total_reward = 0.0
            steps = 0
            for steps in range(1, max_steps + 1):
                action = self.act(obs, greedy=False)
                next_obs, reward, terminated, truncated, _ = self.env.step(action)
                next_key = to_hashable(next_obs)

                q_current = self.q_table[obs_key][action]
                if terminated:
                    target = reward
                else:
                    target = reward + self.discount * float(self.q_table[next_key].max())
                self.q_table[obs_key][action] = q_current + self.learning_rate * (
                    target - q_current
                )

                total_reward += reward
                obs = next_obs
                obs_key = next_key
                if terminated or truncated:
                    break

            history.episode_rewards.append(total_reward)
            history.episode_lengths.append(steps)
            history.epsilons.append(self.epsilon)

            if on_episode_end is not None:
                on_episode_end(episode, total_reward, steps)

            if verbose and (episode + 1) % log_every == 0:
                window = history.episode_rewards[-log_every:]
                avg = sum(window) / len(window)
                print(
                    f"episode {episode + 1:>5}/{episodes} | "
                    f"avg_reward[{log_every}]={avg:8.3f} | "
                    f"epsilon={self.epsilon:.3f} | "
                    f"states_seen={len(self.q_table)}"
                )

        return history

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    def evaluate(
        self,
        episodes: int = 10,
        max_steps: int = 1000,
        render: bool = False,
        seed: Optional[int] = None,
    ) -> List[float]:
        """Run greedy episodes and return the reward of each one."""
        rewards: List[float] = []
        for episode in range(episodes):
            reset_seed = (seed + episode) if seed is not None else None
            obs, _ = self.env.reset(seed=reset_seed)
            total_reward = 0.0
            for _ in range(max_steps):
                if render:
                    self.env.render()
                action = self.act(obs, greedy=True)
                obs, reward, terminated, truncated, _ = self.env.step(action)
                total_reward += reward
                if terminated or truncated:
                    break
            if render:
                self.env.render()
            rewards.append(total_reward)
        return rewards

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def policy(self) -> Dict[Any, int]:
        """Return the greedy action index for every visited state."""
        return {state: int(np.argmax(q)) for state, q in self.q_table.items()}
