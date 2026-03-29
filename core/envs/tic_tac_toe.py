import numpy as np
import gymnasium as gym

class TicTacToeEnv(gym.Env):
    """Environnement de Test Multi-Agents : Morpion classique 3x3."""
    def __init__(self):
        super().__init__()
        self.action_space = gym.spaces.Discrete(9)
        self.observation_space = gym.spaces.Box(low=-1, high=1, shape=(3, 3), dtype=np.int8)
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.board = np.zeros((3, 3), dtype=np.int8)
        self.current_player = 1
        return self._get_obs(), {"legal_actions": self._get_legal_actions()}
        
    def _get_obs(self):
        # Point de vue Invariant/Canonique
        return self.board * self.current_player
        
    def _get_legal_actions(self):
        return [i for i, v in enumerate(self.board.flatten()) if v == 0]
        
    def _check_win(self, player):
        for i in range(3):
            if np.all(self.board[i, :] == player) or np.all(self.board[:, i] == player): return True
        if np.all(np.diag(self.board) == player) or np.all(np.diag(np.fliplr(self.board)) == player): return True
        return False
        
    def step(self, action):
        legal_actions = self._get_legal_actions()
        if action not in legal_actions:
            return self._get_obs(), -10.0, True, False, {"illegal_move": True}
            
        row, col = divmod(action, 3)
        self.board[row, col] = self.current_player
        
        if self._check_win(self.current_player):
            return self._get_obs(), 1.0, True, False, {}
            
        if len(self._get_legal_actions()) == 0:
            return self._get_obs(), 0.0, True, False, {} # Egalité
            
        self.current_player *= -1
        return self._get_obs(), 0.0, False, False, {"legal_actions": self._get_legal_actions()}
