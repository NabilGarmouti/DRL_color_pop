import numpy as np
import gymnasium as gym
from gymnasium import spaces
from core.game_logic import ConnectFourGame

class ConnectFourEnv(gym.Env):
    """
    Environnement compatible OpenAI Gymnasium pour Connect Four.
    Conçu pour l'entraînement d'algorithmes de Deep RL (ex: SB3).
    """
    metadata = {"render_modes": ["ansi", "human"]}

    def __init__(self, render_mode=None):
        super().__init__()
        self.game = ConnectFourGame()
        self.render_mode = render_mode
        
        # Le DRL a besoin de connaitre l'étendue stricte du terrain de jeu
        self.action_space = spaces.Discrete(self.game.cols)
        
        # L'observation est la grille : -1 (ennemi), 0 (vide), 1 (nous)
        self.observation_space = spaces.Box(
            low=-1, 
            high=1, 
            shape=(self.game.rows, self.game.cols), 
            dtype=np.int8
        )
        
        self.current_player = 1
        self.done = False

    def reset(self, seed=None, options=None):
        """
        Nouveau format Gym: reset retourne observation ET le dict d'info.
        """
        super().reset(seed=seed)
        self.game.reset_board()
        self.current_player = 1
        self.done = False
        
        obs = self._get_observation()
        info = {'legal_actions': self.game.get_valid_locations()}
        
        return obs, info

    def step(self, action: int):
        """
        Nouveau format Gym: step retourne (obs, reward, terminated, truncated, info).
        """
        if self.done:
            # En théorie le DRL ne fait pas ça s'il a bien reçu 'terminated=True'
            return self._get_observation(), 0.0, True, False, self._get_info()

        # REWARD SHAPING : Punition des coups illégaux 
        # C’est la pierre angulaire qui permet aux algorithmes PPO/DQN standards 
        # d'apprendre à ne pas bourriner une colonne pleine.
        if not self.game.is_valid_location(action):
            self.done = True
            # L'agent est bête et joue sur une colonne pleine: on coupe le jeu et 
            # on donne une récompense très négative !
            reward = -10.0
            info = self._get_info()
            info['illegal_move'] = True
            return self._get_observation(), reward, True, False, info

        # Coup Légal: L'agent joue son coup
        row = self.game.get_next_open_row(action)
        self.game.drop_piece(row, action, self.current_player)

        # Vérifications post-action
        reward = 0.0
        terminated = False
        
        if self.game.check_win(self.current_player):
            terminated = True
            self.done = True
            reward = 1.0  # Victoire éclatante
        elif self.game.is_draw():
            terminated = True
            self.done = True
            reward = 0.0  # Nul absolu, pas de récompense (ou petit bonus neutre)

        # Inversion canonique (tour suivant)
        if not terminated:
            self.current_player *= -1

        return self._get_observation(), reward, terminated, False, self._get_info()

    def get_legal_actions(self) -> list:
        return self.game.get_valid_locations()

    def _get_info(self) -> dict:
        return {'legal_actions': self.game.get_valid_locations()}

    def _get_observation(self) -> np.ndarray:
        return self.game.board * self.current_player

    def get_raw_board(self) -> np.ndarray:
        return self.game.board.copy()
