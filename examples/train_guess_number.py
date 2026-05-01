"""Train a Q-learning agent on the higher/lower guessing game.

The Game module supports the full ``max_value=1000`` puzzle, but
vanilla tabular Q-learning is a poor fit for it: the action space is
huge, the per-step reward is uninformative, and there's no
generalization between similar ``(lo, hi)`` states. So we run the
demo with reward shaping on (``shaped_reward=True``), which gives
``log2(old_range / new_range)`` per guess and turns binary search
into the explicit gradient.

Set ``shaped_reward=False`` below to see how badly the literal
``-1`` per-step reward learns.
"""

from __future__ import annotations

import math
from statistics import mean

from ml_harness import evaluate, run
from examples.guess_number import Game


MAX_VALUE = 63
EPISODES = 3000
SHAPED = True


def main() -> None:
    optimal = math.ceil(math.log2(MAX_VALUE + 1))
    max_steps = 2 * MAX_VALUE.bit_length() + 20

    agent, history = run(
        Game,
        game_kwargs={"max_value": MAX_VALUE, "shaped_reward": SHAPED},
        episodes=EPISODES,
        max_steps=max_steps,
        agent_kwargs={
            "learning_rate": 0.3,
            "discount": 0.95,
            "epsilon_start": 1.0,
            "epsilon_end": 0.02,
            "epsilon_decay_episodes": int(EPISODES * 0.7),
        },
        seed=0,
        log_every=max(1, EPISODES // 10),
    )

    # Re-evaluate guess counts with the unshaped game so the number is
    # comparable to "optimal binary-search guesses" regardless of what
    # the agent was trained on.
    from ml_harness import GameEnv

    eval_env = GameEnv(Game, game_kwargs={"max_value": MAX_VALUE, "shaped_reward": False})
    agent.env = eval_env
    eval_rewards = agent.evaluate(episodes=200, max_steps=max_steps, seed=10_000)
    avg_guesses = -mean(eval_rewards) + 1  # unshaped reward = -(guesses - 1)
    print(
        f"\nmax_value={MAX_VALUE}  shaped_reward={SHAPED}  "
        f"optimal binary-search guesses={optimal}  "
        f"learned avg guesses={avg_guesses:.2f}"
    )
    print(f"Q-table size: {len(agent.q_table)} states")


if __name__ == "__main__":
    main()
