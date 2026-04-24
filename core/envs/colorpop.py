import numpy as np
from core.envs.base import Environment

class ColorPopEnv(Environment):
    """
    Jeu Principal : ColorPop (Mode Multi-Joueurs avec Couleurs Secrètes).
    """
    def __init__(self, width=10, height=10, num_colors=5):
        self.width = width
        self.height = height
        self.num_colors = num_colors
        self.board = np.zeros((self.height, self.width), dtype=np.int8)
        self.current_player = 1
        self.scores = {1: 0, -1: 0}
        self.secret_colors = {1: 1, -1: 2}
        
    def _find_group(self, r, c):
        color = self.board[r, c]
        if color == 0: return []
        stack = [(r, c)]
        group = []
        visited = set()
        
        while stack:
            curr_r, curr_c = stack.pop()
            if (curr_r, curr_c) in visited: continue
            visited.add((curr_r, curr_c))
            group.append((curr_r, curr_c))
            
            for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
                nr, nc = curr_r + dr, curr_c + dc
                if 0 <= nr < self.height and 0 <= nc < self.width:
                    if self.board[nr, nc] == color and (nr, nc) not in visited:
                        stack.append((nr, nc))
        return group
        
    def _smooth_board(self, max_allowed=5):
        smoothed = False
        while not smoothed:
            smoothed = True
            visited = np.zeros((self.height, self.width), dtype=bool)
            for r in range(self.height):
                for c in range(self.width):
                    if not visited[r, c] and self.board[r, c] != 0:
                        group = self._find_group(r, c)
                        for gr, gc in group:
                            visited[gr, gc] = True
                        if len(group) > max_allowed:
                            target_idx = np.random.randint(len(group))
                            rr, cc = group[target_idx]
                            old_color = self.board[rr, cc]
                            new_color = old_color
                            while new_color == old_color:
                                new_color = np.random.randint(1, self.num_colors + 1)
                            self.board[rr, cc] = new_color
                            smoothed = False
                            
    def reset(self):
        self.board = np.random.randint(1, self.num_colors + 1, size=(self.height, self.width)).astype(np.int8)
        self._smooth_board(max_allowed=5)
        
        # Assignation aléatoire des couleurs secrètes
        colors = list(range(1, self.num_colors + 1))
        np.random.shuffle(colors)
        self.secret_colors = {1: colors[0], -1: colors[1]}
        
        self.current_player = 1
        self.scores = {1: 0, -1: 0}
        return self.board.copy(), {}
        
    def get_available_actions(self):
        visited = np.zeros((self.height, self.width), dtype=bool)
        legal = set()
        for r in range(self.height):
            for c in range(self.width):
                if not visited[r, c] and self.board[r, c] != 0:
                    group = self._find_group(r, c)
                    for gr, gc in group:
                        visited[gr, gc] = True
                    if len(group) >= 2:
                        for gr, gc in group:
                            legal.add(gr * self.width + gc)
        return list(legal)
        
    def is_game_over(self):
        return len(self.get_available_actions()) == 0

    def encode_state(self):
        # On passe la grille ET la couleur secrète du joueur courant au réseau de neurones !
        board_array = (self.board.flatten() / self.num_colors).astype(np.float32)
        my_color = np.array([self.secret_colors[self.current_player] / self.num_colors], dtype=np.float32)
        return np.concatenate([board_array, my_color])
        
    def get_current_player(self):
        return self.current_player

    def _apply_gravity(self):
        for c in range(self.width):
            col_data = self.board[:, c]
            non_zeros = col_data[col_data != 0]
            zeros = np.zeros(self.height - len(non_zeros), dtype=np.int8)
            self.board[:, c] = np.concatenate([zeros, non_zeros])
            
        non_empty_cols = [c for c in range(self.width) if np.any(self.board[:, c] != 0)]
        new_board = np.zeros_like(self.board)
        for i, c in enumerate(non_empty_cols):
            new_board[:, i] = self.board[:, c]
        self.board = new_board

    def step(self, action):
        legal_actions = self.get_available_actions()
        if action not in legal_actions:
            return self.board.copy(), 0.0, self.is_game_over(), {"illegal": True}
            
        r, c = divmod(action, self.width)
        popped_color = self.board[r, c]
        group = self._find_group(r, c)
        
        for gr, gc in group:
            self.board[gr, gc] = 0
            
        self._apply_gravity()
        
        # Stratégie de Couleurs Secrètes : les points vont UNIQUEMENT à la faction correspondante
        size = len(group)
        pts = float(size * size)
        
        if popped_color == self.secret_colors[1]:
            self.scores[1] += pts
        elif popped_color == self.secret_colors[-1]:
            self.scores[-1] += pts
            
        terminated = self.is_game_over()
        
        if terminated:
            if np.all(self.board == 0):
                # Points bonus éventuels ignorés pour garder un focus colorimétrique pur
                pass
                
            p1_score = self.scores[1]
            p2_score = self.scores[-1]
            
            if p1_score > p2_score:
                reward = 1.0 if self.current_player == 1 else -1.0
            elif p2_score > p1_score:
                reward = 1.0 if self.current_player == -1 else -1.0
            else:
                reward = 0.0
                
            return self.board.copy(), reward, True, {"pts_scored": pts}
            
        self.current_player *= -1
        return self.board.copy(), 0.0, False, {"pts_scored": pts}
