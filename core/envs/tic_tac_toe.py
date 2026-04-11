import numpy as np
from core.envs.base import Environment

class TicTacToeEnv(Environment):
    """Environnement de Test Multi-Agents : Morpion classique 3x3 sans Gym."""
    def __init__(self):
        self.board = np.zeros((3, 3), dtype=np.int8)
        self.current_player = 1
        
    def reset(self):
        self.board = np.zeros((3, 3), dtype=np.int8)
        self.current_player = 1
        return self._get_obs(), {}
        
    def _get_obs(self):
        # Point de vue Invariant/Canonique (L'IA voit toujours ses pions comme 1)
        return self.board * self.current_player
        
    def get_available_actions(self):
        if self.is_game_over(): return []
        return [i for i, v in enumerate(self.board.flatten()) if v == 0]
        
    def _check_win(self, player):
        for i in range(3):
            if np.all(self.board[i, :] == player) or np.all(self.board[:, i] == player): return True
        if np.all(np.diag(self.board) == player) or np.all(np.diag(np.fliplr(self.board)) == player): return True
        return False
        
    def is_game_over(self):
        return self._check_win(1) or self._check_win(-1) or len([i for i, v in enumerate(self.board.flatten()) if v == 0]) == 0
        
    def step(self, action):
        legal_actions = self.get_available_actions()
        if action not in legal_actions:
            # Action interdite bloquée sans punition massive arbitraire
            return self._get_obs(), 0.0, self.is_game_over(), {"illegal": True}
            
        row, col = divmod(action, 3)
        self.board[row, col] = self.current_player
        
        if self._check_win(self.current_player):
            # Le joueur courant vient de gagner
            return self._get_obs(), 1.0, True, {}
            
        if self.is_game_over(): # Egalité
            return self._get_obs(), 0.0, True, {} 
            
        self.current_player *= -1
        # Retourne 0.0 pour une étape normale
        return self._get_obs(), 0.0, False, {}

    def encode_state(self):
        """Vecteur d'état pur pour les réseaux Dense (One-Hot flattening)."""
        return self._get_obs().flatten().astype(np.float32)

    def get_current_player(self):
        return self.current_player
