"""Gymnasium environment wrapper around a researcher-authored Game.

The wrapper keeps the researcher's API as small as possible while
exposing a fully Gymnasium-compatible ``Env``:

* Action space: ``Discrete(n)`` where ``n`` is the size of the action
  list returned by ``get_possible_actions()`` at construction time.
  The action set is assumed to be static across the lifetime of the
  game (a common assumption for tabular RL). If the game returns a
  shorter list later, illegal action indices are clipped.
* Observation space: a permissive placeholder. Tabular learners do
  not require a typed observation space, so we avoid forcing the
  researcher to declare one. If you need a strict observation space
  for a third-party algorithm, override ``observation_space`` after
  construction.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple, Type

import gymnasium as gym
import numpy as np
from gymnasium import spaces


def to_hashable(obs: Any) -> Any:
    """Best-effort conversion of an observation into a hashable key.

    Supports nested dicts, lists, tuples and numpy arrays. Anything
    already hashable is returned untouched.
    """
    if isinstance(obs, dict):
        return tuple(sorted((k, to_hashable(v)) for k, v in obs.items()))
    if isinstance(obs, (list, tuple)):
        return tuple(to_hashable(v) for v in obs)
    if isinstance(obs, np.ndarray):
        return tuple(obs.flatten().tolist())
    return obs


class GameEnv(gym.Env):
    """Wraps a Game class (or instance) as a Gymnasium environment."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        game: "Type | Callable | Any",
        game_kwargs: Optional[Dict[str, Any]] = None,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        self._game_kwargs = dict(game_kwargs or {})
        self._game_factory: Optional[Callable[..., Any]]
        if isinstance(game, type) or callable(game):
            self._game_factory = game  # type: ignore[assignment]
            self.game = game(**self._game_kwargs)
        else:
            self._game_factory = None
            self.game = game

        actions = list(self.game.get_possible_actions())
        if not actions:
            raise ValueError(
                "Game.get_possible_actions() returned an empty list; "
                "at least one action is required to build an action space."
            )
        self._actions = actions
        self.action_space = spaces.Discrete(len(actions))
        # Permissive observation space. Tabular Q-learning hashes obs
        # directly, so we don't need a typed space here.
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(1,), dtype=np.float32
        )
        self.render_mode = render_mode

    @property
    def actions(self):
        """Return the action labels indexed by the discrete action space."""
        return list(self._actions)

    def _rebuild_game(self) -> None:
        if self._game_factory is None:
            return
        self.game = self._game_factory(**self._game_kwargs)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            try:
                self.game.seed(seed)
            except AttributeError:
                pass

        reset_fn = getattr(self.game, "reset", None)
        if callable(reset_fn):
            obs = reset_fn()
            if obs is None:
                obs = self.game.get_observation()
        else:
            self._rebuild_game()
            obs = self.game.get_observation()

        return obs, {}

    def step(self, action: int) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
        if not isinstance(action, (int, np.integer)):
            action = int(action)
        action = int(np.clip(action, 0, len(self._actions) - 1))
        action_label = self._actions[action]

        result = self.game.step(action_label)
        reward, terminated, info = self._normalise_step(result)
        obs = self.game.get_observation()
        return obs, float(reward), bool(terminated), False, dict(info)

    @staticmethod
    def _normalise_step(result: Any) -> Tuple[float, bool, Dict[str, Any]]:
        """Accept several conventions for ``Game.step`` return values."""
        if result is None:
            return 0.0, False, {}
        if isinstance(result, tuple):
            if len(result) == 3:
                reward, done, info = result
                return float(reward), bool(done), dict(info or {})
            if len(result) == 2:
                reward, done = result
                return float(reward), bool(done), {}
            if len(result) == 1:
                return float(result[0]), False, {}
        # Single scalar reward, no terminal signal.
        return float(result), False, {}

    def render(self) -> None:
        render_fn = getattr(self.game, "render", None)
        if callable(render_fn):
            render_fn()
