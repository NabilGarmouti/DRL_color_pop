import gymnasium as gym

class LineWorldEnv(gym.Env):
    """Environnement de Test 1D : Un couloir ligne."""
    def __init__(self, size=5):
        super().__init__()
        self.size = size
        self.action_space = gym.spaces.Discrete(2) # 0: Gauche, 1: Droite
        self.observation_space = gym.spaces.Discrete(self.size)
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.state = 0 # Commence à uxtrème gauche
        return self.state, {}
        
    def step(self, action):
        if action == 1: self.state = min(self.size - 1, self.state + 1)
        elif action == 0: self.state = max(0, self.state - 1)
        
        terminated = (self.state == self.size - 1)
        # Punition pour chaque pas pour forcer le chemin le plus court
        reward = 1.0 if terminated else -0.01 
        
        return self.state, reward, terminated, False, {}
