"""High-level entry points for the harness.

These helpers exist so the typical "import a game, train an agent on
it" workflow is one function call.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Type

from ml_harness.agents.q_learning import QLearningAgent, TrainHistory
from ml_harness.env import GameEnv


def run(
    game: "Type | Any",
    game_kwargs: Optional[Dict[str, Any]] = None,
    episodes: int = 1000,
    max_steps: int = 1000,
    agent_kwargs: Optional[Dict[str, Any]] = None,
    seed: Optional[int] = None,
    verbose: bool = True,
    log_every: int = 50,
) -> Tuple[QLearningAgent, TrainHistory]:
    """Train a Q-learning agent on a researcher-authored game.

    Parameters
    ----------
    game:
        Either a Game class (will be instantiated with ``game_kwargs``)
        or a fully-constructed game instance.
    game_kwargs:
        Keyword arguments forwarded to the game's ``__init__``.
    episodes, max_steps:
        Training loop budget.
    agent_kwargs:
        Forwarded to :class:`QLearningAgent` (e.g. ``learning_rate``,
        ``discount``, ``epsilon_start``).
    seed:
        Optional RNG seed; both the agent and the environment resets
        receive deterministic seeds derived from it.
    verbose, log_every:
        Console logging controls.
    """
    env = GameEnv(game, game_kwargs=game_kwargs)
    agent_kwargs = dict(agent_kwargs or {})
    agent_kwargs.setdefault("seed", seed)
    agent = QLearningAgent(env, **agent_kwargs)
    history = agent.train(
        episodes=episodes,
        max_steps=max_steps,
        seed=seed,
        verbose=verbose,
        log_every=log_every,
    )
    return agent, history


def evaluate(
    agent: QLearningAgent,
    episodes: int = 10,
    max_steps: int = 1000,
    render: bool = False,
    seed: Optional[int] = None,
) -> List[float]:
    """Run greedy evaluation episodes for a trained agent."""
    return agent.evaluate(
        episodes=episodes, max_steps=max_steps, render=render, seed=seed
    )
