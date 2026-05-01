"""A tiny grid-world game written against the harness template.

The agent starts in the top-left corner of an N x N grid and must
reach the bottom-right corner. Each step costs -0.04, reaching the
goal yields +1.0, and bumping into the wall is allowed but wastes a
step.

This file is meant to double as documentation for how to author a
game: every method the harness needs is implemented here.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Tuple


class Game:
    ACTIONS = ["up", "down", "left", "right"]

    def __init__(self, size: int = 5, step_penalty: float = -0.04) -> None:
        self.size = int(size)
        self.step_penalty = float(step_penalty)
        self.goal = (self.size - 1, self.size - 1)
        self._rng = random.Random()
        self.reset()

    # ------------------------------------------------------------------
    # Required harness API
    # ------------------------------------------------------------------
    def reset(self) -> Tuple[int, int]:
        self.pos = (0, 0)
        self.done = False
        return self.get_observation()

    def get_possible_actions(self) -> List[str]:
        return list(self.ACTIONS)

    def get_observation(self) -> Tuple[int, int]:
        return self.pos

    def step(self, action: str) -> Tuple[float, bool, Dict[str, Any]]:
        if self.done:
            return 0.0, True, {"reason": "already_done"}

        r, c = self.pos
        if action == "up":
            r = max(0, r - 1)
        elif action == "down":
            r = min(self.size - 1, r + 1)
        elif action == "left":
            c = max(0, c - 1)
        elif action == "right":
            c = min(self.size - 1, c + 1)
        self.pos = (r, c)

        if self.pos == self.goal:
            self.done = True
            return 1.0, True, {"reason": "goal"}
        return self.step_penalty, False, {}

    # ------------------------------------------------------------------
    # Optional hooks
    # ------------------------------------------------------------------
    def render(self) -> None:
        for r in range(self.size):
            row = []
            for c in range(self.size):
                if (r, c) == self.pos:
                    row.append("A")
                elif (r, c) == self.goal:
                    row.append("G")
                else:
                    row.append(".")
            print(" ".join(row))
        print()

    def seed(self, seed: int) -> None:
        self._rng.seed(seed)
