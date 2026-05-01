"""Game base class / template.

Researchers author a game by subclassing :class:`Game` (or by simply
defining a class with the same method signatures - duck typing works
too). The harness only relies on this contract:

    __init__(self, **kwargs)
        Construct the game. Any keyword arguments forwarded by the
        harness (``game_kwargs``) are passed in here.

    reset(self) -> observation
        Reset to a fresh starting state and return the initial
        observation. Called at the start of every episode.

    get_possible_actions(self) -> list
        Return the list of legal actions. Each element can be any
        Python value (an int label, a string, a tuple, ...). The
        action set must have a fixed size across the lifetime of the
        game - that size determines the Gymnasium action space.

    get_observation(self) -> hashable
        Return the current observation. For tabular Q-learning the
        observation must be hashable (or convertible: dicts, lists,
        numpy arrays are normalised automatically by the harness).

    step(self, action) -> (reward: float, done: bool, info: dict)
        Apply ``action`` (one of the values from
        ``get_possible_actions``) and return the immediate reward, a
        terminal flag, and an optional info dict.

Optional hooks:

    render(self)
        Print or otherwise visualise the current state. Called when
        the harness is asked to render an episode.

    seed(self, seed)
        Seed any internal RNG. Called by ``GameEnv.reset(seed=...)``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple


class Game:
    """Default no-op implementation of the game contract.

    Subclass and override the methods you care about. Defaults are
    intentionally trivial so that a minimal stub still loads without
    raising.
    """

    def __init__(self, **kwargs: Any) -> None:  # noqa: D401
        pass

    def reset(self) -> Any:
        """Reset the game and return the initial observation.

        The default implementation just returns ``get_observation()``
        so that games whose ``__init__`` already sets the starting
        state work out of the box.
        """
        return self.get_observation()

    def get_possible_actions(self) -> List[Any]:
        return []

    def get_observation(self) -> Any:
        return ()

    def step(self, action: Any) -> Tuple[float, bool, Dict[str, Any]]:
        return 0.0, True, {}

    def render(self) -> None:  # pragma: no cover - optional hook
        return None

    def seed(self, seed: int) -> None:  # pragma: no cover - optional hook
        return None
