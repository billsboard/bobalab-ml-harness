"""ML Game Harness.

A small framework for plugging researcher-authored games (following the
`SampleGame.py` template) into a Gymnasium environment and training an
ML agent (currently tabular Q-learning) on them with a single call.

Typical usage:

    from ml_harness import run
    from my_game import Game

    agent, history = run(Game, episodes=2000)
"""

from ml_harness.game import Game
from ml_harness.env import GameEnv
from ml_harness.js_game import JsGame, JsGameError
from ml_harness.agents.q_learning import QLearningAgent
from ml_harness.harness import run, evaluate

__all__ = [
    "Game",
    "GameEnv",
    "JsGame",
    "JsGameError",
    "QLearningAgent",
    "run",
    "evaluate",
]
