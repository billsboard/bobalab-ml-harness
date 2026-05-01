# ML Game Harness

A small framework that lets a researcher author a game by filling in a
five-method Python template and immediately train an ML agent
(currently tabular Q-learning, on top of [Gymnasium](https://gymnasium.farama.org/))
on it with one function call.

## Install

```bash
pip install -r requirements.txt
```

Python 3.9+ is required.

## Authoring a game

Copy [`SampleGame.py`](./SampleGame.py) and implement the five
methods. The full contract:

| Method | Purpose |
| --- | --- |
| `__init__(self, **kwargs)` | Construct the game. `game_kwargs` from the harness arrive here. |
| `reset(self) -> observation` | Reset to a starting state and return the initial observation. |
| `get_possible_actions(self) -> list` | Return the legal actions. The list size is the discrete action-space size. |
| `get_observation(self) -> hashable` | Return the current observation. Dicts, lists, tuples and numpy arrays are auto-hashed. |
| `step(self, action) -> (reward, done, info)` | Apply `action`, return immediate reward, terminal flag, and an info dict. |

Optional hooks:

* `render(self)` — printed by `evaluate(..., render=True)`.
* `seed(self, seed)` — called when the env is reset with a seed.

A fully-worked example lives in
[`examples/grid_world.py`](./examples/grid_world.py).

## Training an agent

```python
from ml_harness import run, evaluate
from examples.grid_world import Game

agent, history = run(
    Game,
    game_kwargs={"size": 5},
    episodes=800,
    agent_kwargs={"learning_rate": 0.2, "discount": 0.95},
    seed=0,
)

print("Greedy eval:", evaluate(agent, episodes=5))
```

Or run the bundled demo:

```bash
python -m examples.train_grid_world
```

## What `run` does for you

1. Wraps your `Game` in a Gymnasium `Env`
   ([`ml_harness.GameEnv`](./ml_harness/env.py)) — discrete action
   space sized from `get_possible_actions()`, observation-to-key
   hashing, optional seeding.
2. Constructs a tabular
   [`QLearningAgent`](./ml_harness/agents/q_learning.py) with
   epsilon-greedy exploration and a linear epsilon schedule.
3. Runs the training loop, logging average reward every `log_every`
   episodes, and returns both the trained agent and a `TrainHistory`
   (per-episode rewards, lengths, and epsilons; helper
   `history.moving_average(window)` for plotting).

## Package layout

```
ml_harness/
    __init__.py        # public API: Game, GameEnv, QLearningAgent, run, evaluate
    game.py            # Game base class / template contract
    env.py             # Gymnasium wrapper around a Game
    harness.py         # run() / evaluate() one-call helpers
    agents/
        q_learning.py  # tabular Q-learning agent
examples/
    grid_world.py        # sample researcher-authored game
    train_grid_world.py  # end-to-end training demo
SampleGame.py          # minimal copy-me template
```

## Adding more agents

`QLearningAgent` only relies on the standard Gymnasium `Env` API, so
new agents (DQN, policy gradients, etc.) can be dropped into
`ml_harness/agents/` and exposed through `ml_harness.agents.__init__`
without touching the game contract.
