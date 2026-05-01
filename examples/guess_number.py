"""Higher-or-lower number guessing game.

The agent must guess a hidden integer in ``[1, max_value]``. After each
guess the game responds with feedback - "higher", "lower", or
"correct" - which the agent observes as the updated valid range.

Contract recap (see ``SampleGame.py`` for the template):

* ``__init__(max_value=1000, max_guesses=None)`` configures the puzzle.
* ``reset`` picks a fresh random target.
* ``get_possible_actions`` returns every legal guess ``1..max_value``.
  Note this means the discrete action space is ``max_value`` wide -
  fine for tabular Q-learning at small/medium ``max_value`` (say
  <= 127), and a great stress test for the harness at the full 1000.
* ``get_observation`` returns ``(lo, hi)``: the smallest and largest
  values the target could still be, given prior feedback. Optimal play
  is a binary search that always guesses near the midpoint.
* ``step`` returns ``-1`` per guess and ``0`` on the correct one, so
  total return = ``-(#guesses - 1)``. Optimal expected return is about
  ``-log2(max_value)``.

  Set ``shaped_reward=True`` to instead receive
  ``log2(old_range / new_range)`` per guess (and a +1 bonus on the
  correct guess). This makes binary search the explicit gradient and
  is what you want if you're training a tabular learner at non-trivial
  ``max_value`` - the unshaped reward gives almost no signal until the
  agent stumbles onto the answer, which a 1000-wide action space makes
  vanishingly rare.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple


class Game:
    def __init__(
        self,
        max_value: int = 1000,
        max_guesses: Optional[int] = None,
        shaped_reward: bool = False,
    ) -> None:
        if max_value < 2:
            raise ValueError("max_value must be at least 2")
        self.max_value = int(max_value)
        # Default cap: ~2x the optimal binary-search depth. Generous
        # enough for the agent to learn, tight enough to terminate
        # runaway random play.
        self.max_guesses = (
            int(max_guesses)
            if max_guesses is not None
            else max(20, 2 * self.max_value.bit_length())
        )
        self.shaped_reward = bool(shaped_reward)
        self._rng = random.Random()
        self.target = 0
        self.lo = 1
        self.hi = self.max_value
        self.guesses_left = self.max_guesses
        self.done = False
        self.last_feedback = "start"
        self.reset()

    # ------------------------------------------------------------------
    # Required harness API
    # ------------------------------------------------------------------
    def reset(self) -> Tuple[int, int]:
        self.target = self._rng.randint(1, self.max_value)
        self.lo = 1
        self.hi = self.max_value
        self.guesses_left = self.max_guesses
        self.done = False
        self.last_feedback = "start"
        return self.get_observation()

    def get_possible_actions(self) -> List[int]:
        return list(range(1, self.max_value + 1))

    def get_observation(self) -> Tuple[int, int]:
        return (self.lo, self.hi)

    def step(self, action: int) -> Tuple[float, bool, Dict[str, Any]]:
        if self.done:
            return 0.0, True, {"reason": "already_done"}

        guess = int(action)
        self.guesses_left -= 1
        old_range = max(1, self.hi - self.lo + 1)

        if guess == self.target:
            self.done = True
            self.last_feedback = "correct"
            reward = 1.0 if self.shaped_reward else 0.0
            return reward, True, {
                "reason": "correct",
                "target": self.target,
                "guess": guess,
            }

        if guess < self.target:
            self.lo = max(self.lo, guess + 1)
            self.last_feedback = "higher"
        else:
            self.hi = min(self.hi, guess - 1)
            self.last_feedback = "lower"

        new_range = max(1, self.hi - self.lo + 1)
        if self.shaped_reward:
            # log2 of how much we shrunk the search space. A perfect
            # midpoint guess shrinks by a factor of ~2 -> reward ~+1.
            # An out-of-range guess that learns nothing -> reward 0.
            reward = math.log2(old_range / new_range)
        else:
            reward = -1.0

        if self.guesses_left <= 0 or self.lo > self.hi:
            self.done = True
            return reward, True, {
                "reason": "exhausted",
                "target": self.target,
                "guess": guess,
            }
        return reward, False, {"feedback": self.last_feedback, "guess": guess}

    # ------------------------------------------------------------------
    # Optional hooks
    # ------------------------------------------------------------------
    def render(self) -> None:
        print(
            f"range=[{self.lo}, {self.hi}] "
            f"guesses_left={self.guesses_left} "
            f"last={self.last_feedback}"
        )

    def seed(self, seed: int) -> None:
        self._rng.seed(seed)
