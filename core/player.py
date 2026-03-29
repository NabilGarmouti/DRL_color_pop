import numpy as np

class RandomPlayer:
    """Agent probabiliste pur pour l'environnement ColorPop (Solo)."""
    def get_action(self, observation: np.ndarray, legal_actions: list) -> int:
        if not legal_actions:
            return -1
        return int(np.random.choice(legal_actions))
