import numpy as np

class RandomPlayer:
    """Agent probabiliste pur pour l'environnement ColorPop (Solo)."""
    def get_action(self, observation: np.ndarray, legal_actions: list, fake_env=None, **kwargs) -> int:
        if not legal_actions:
            return -1
        return int(np.random.choice(legal_actions))
        
    def remember(self, *args, **kwargs):
        pass # Pas de mémoire pour le Random
        
    def train_step(self, *args, **kwargs):
        pass # Pas d'entraînement pour le Random
