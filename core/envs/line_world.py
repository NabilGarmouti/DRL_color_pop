import numpy as np
from core.envs.base import Environment

class LineWorldEnv(Environment):
    """Environnement de Test 1D : Un couloir ligne."""
    def __init__(self, size=7):
        self.size = size
        self.state = size // 2 # Commence au milieu (Req. Professeur)
        
    def reset(self):
        self.state = self.size // 2
        return self.state, {}
        
    def get_available_actions(self):
        """Bloque les actions illégales (les murs)."""
        if self.is_game_over(): return []
        actions = []
        if self.state > 0: actions.append(0)           # 0: Gauche
        if self.state < self.size - 1: actions.append(1) # 1: Droite
        return actions
        
    def step(self, action):
        if action not in self.get_available_actions():
            # Action illégale filtrée, pas de pénalité arbitraire de Gym.
            return self.state, 0.0, self.is_game_over(), {"illegal": True}
            
        if action == 1: self.state += 1
        elif action == 0: self.state -= 1
        
        terminated = self.is_game_over()
        # Plus de '-0.01' manuel. On a un reward propre uniquement à la cible.
        reward = 1.0 if terminated else 0.0 
        
        return self.state, reward, terminated, {}

    def is_game_over(self):
        return self.state == self.size - 1

    def encode_state(self):
        """Vecteur d'état OHE (One-Hot Encoded) pour l'IA linéaire."""
        vec = np.zeros(self.size, dtype=np.float32)
        vec[self.state] = 1.0
        return vec
        
    def get_current_player(self):
        return 1
