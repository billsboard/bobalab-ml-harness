"""End-to-end demo: train a Q-learning agent on the grid-world game."""

from __future__ import annotations

from ml_harness import evaluate, run
from examples.grid_world import Game


def main() -> None:
    agent, history = run(
        Game,
        game_kwargs={"size": 5},
        episodes=800,
        max_steps=200,
        agent_kwargs={
            "learning_rate": 0.2,
            "discount": 0.95,
            "epsilon_start": 1.0,
            "epsilon_end": 0.05,
            "epsilon_decay_episodes": 500,
        },
        seed=0,
        log_every=100,
    )

    eval_rewards = evaluate(agent, episodes=5, max_steps=200, seed=1000)
    print("\nGreedy eval rewards:", [round(r, 3) for r in eval_rewards])
    print(f"Q-table size: {len(agent.q_table)} states")


if __name__ == "__main__":
    main()
