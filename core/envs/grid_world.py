import numpy as np
from core.envs.base import Environment

class GridWorldEnv(Environment):
    """Environnement de Test 2D : Labyrinthe Grid 5x5."""
    def __init__(self, size=5): # Modification : Taille fixée à 5x5 par le prof
        self.size = size
        self.state = np.array([0, 0])
        self.goal = np.array([self.size-1, self.size-1])
        
    def reset(self):
        self.state = np.array([0, 0])
        return self.state.copy(), {}
        
    def get_available_actions(self):
        """Masque retirant les murs"""
        if self.is_game_over(): return []
        actions = []
        if self.state[0] > 0: actions.append(0) # Haut
        if self.state[0] < self.size - 1: actions.append(1) # Bas
        if self.state[1] > 0: actions.append(2) # Gauche
        if self.state[1] < self.size - 1: actions.append(3) # Droite
        return actions
        
    def step(self, action):
        if action not in self.get_available_actions():
            return self.state.copy(), 0.0, self.is_game_over(), {"illegal": True}
            
        moves = {0: [-1, 0], 1: [1, 0], 2: [0, -1], 3: [0, 1]}
        self.state = self.state + moves[action]
        
        terminated = self.is_game_over()
        reward = 1.0 if terminated else 0.0
        
        return self.state.copy(), reward, terminated, {}

    def is_game_over(self):
        return np.array_equal(self.state, self.goal)

    def encode_state(self):
        """Vecteur One-Hot plat de taille 25. Dense Layer Ready."""
        vec = np.zeros(self.size * self.size, dtype=np.float32)
        idx = self.state[0] * self.size + self.state[1]
        vec[idx] = 1.0
        return vec
        
    def get_current_player(self):
        return 1
