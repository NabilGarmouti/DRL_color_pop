import numpy as np
import gymnasium as gym

class GridWorldEnv(gym.Env):
    """Environnement de Test 2D : Trouver la sortie."""
    def __init__(self, size=4):
        super().__init__()
        self.size = size
        self.action_space = gym.spaces.Discrete(4) # 0: U, 1: D, 2: L, 3: R
        self.observation_space = gym.spaces.MultiDiscrete([size, size])
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.state = np.array([0, 0])
        self.goal = np.array([self.size-1, self.size-1])
        return self.state.copy(), {}
        
    def step(self, action):
        moves = {0: [-1, 0], 1: [1, 0], 2: [0, -1], 3: [0, 1]}
        new_state = self.state + moves[action]
        self.state = np.clip(new_state, 0, self.size - 1)
        
        terminated = np.array_equal(self.state, self.goal)
        reward = 1.0 if terminated else -0.01
        
        return self.state.copy(), reward, terminated, False, {}


# a ne pas utiliser "gym"
# contrat d'env
