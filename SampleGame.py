"""Template a researcher copies to author a new game.

Implement these five methods (the names matter, the signatures are
checked by the harness) and the harness can train an agent on your
game with one call:

    from ml_harness import run
    from SampleGame import Game

    agent, history = run(Game, episodes=2000)

See ``examples/grid_world.py`` for a fully-worked example.
"""


class Game:
    def __init__(self, **kwargs):
        """Construct the game. Forwarded ``game_kwargs`` arrive here."""
        pass

    def reset(self):
        """Reset to a fresh starting state and return the first observation.

        Called at the start of every training/evaluation episode.
        """
        return self.get_observation()

    def get_possible_actions(self):
        """Return the list of legal actions.

        The size of this list is fixed at construction time and
        determines the size of the agent's discrete action space.
        Each entry can be any Python value - the harness will pass it
        back to ``step`` unchanged.
        """
        return []

    def get_observation(self):
        """Return the current observation.

        For tabular Q-learning the observation must be hashable, but
        plain dicts, lists, tuples and numpy arrays are normalised
        for you by the harness.
        """
        return ()

    def step(self, action):
        """Apply ``action`` and return ``(reward, done, info)``.

        * ``reward`` (float): immediate reward for this step.
        * ``done`` (bool): True if the episode has ended.
        * ``info`` (dict): optional debugging data; may be empty.
        """
        return 0.0, True, {}
