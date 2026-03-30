import numpy as np
import gymnasium as gym

class ColorPopEnv(gym.Env):
    """
    Le Jeu Principal : ColorPop Solo.
    Une grille de couleurs. Cliquer sur un bloc connecté (>=2) le détruit.
    La gravité fait tomber les cubes du haut vers le bas.
    Les colonnes vidées sont translatées vers la gauche (ou droite).
    L'agent joue SOLO pour maximiser son score total.
    """
    def __init__(self, width=10, height=10, num_colors=5):
        super().__init__()
        self.width = width
        self.height = height
        self.num_colors = num_colors
        self.action_space = gym.spaces.Discrete(width * height)
        # L'état est une grille de 0 (vide) à N couleurs.
        self.observation_space = gym.spaces.Box(low=0, high=num_colors, shape=(height, width), dtype=np.int8)
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Remplir la grille de couleurs aléatoires (1 à num_colors)
        self.board = self.np_random.integers(1, self.num_colors + 1, size=(self.height, self.width), dtype=np.int8)
        self.score = 0
        return self.board.copy(), {"legal_actions": self.get_legal_actions()}
        
    def get_legal_actions(self):
        """Retourne les ID (x*width+y) des blocs appartenant à un groupe >= 2."""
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
        
    def _find_group(self, r, c):
        """BFS pour trouver les composantes connexes."""
        color = self.board[r, c]
        if color == 0: return []
        stack = [(r, c)]
        group = []
        visited_local = set()
        
        while stack:
            curr_r, curr_c = stack.pop()
            if (curr_r, curr_c) in visited_local: continue
            visited_local.add((curr_r, curr_c))
            group.append((curr_r, curr_c))
            
            for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]:
                nr, nc = curr_r + dr, curr_c + dc
                if 0 <= nr < self.height and 0 <= nc < self.width:
                    if self.board[nr, nc] == color and (nr, nc) not in visited_local:
                        stack.append((nr, nc))
        return group

    def _apply_gravity(self):
        """
        Fait descendre les blocs (axe Y positif vers le bas) et décale les colonnes non vides vers la gauche.
        """
        # 1. Chute Verticale
        for c in range(self.width):
            col_data = self.board[:, c]
            non_zeros = col_data[col_data != 0]
            zeros = np.zeros(self.height - len(non_zeros), dtype=np.int8)
            # Les zéros s'accumulent en haut (index 0), la matière en bas (index height-1)
            self.board[:, c] = np.concatenate([zeros, non_zeros])
            
        # 2. Décalage Horizontal vers la gauche
        non_empty_cols = [c for c in range(self.width) if np.any(self.board[:, c] != 0)]
        new_board = np.zeros_like(self.board)
        for i, c in enumerate(non_empty_cols):
            new_board[:, i] = self.board[:, c]
        self.board = new_board

    def step(self, action):
        legal_actions = self.get_legal_actions()
        if action not in legal_actions:
            # Reward shaping : Punition sans Forcer le Game Over pour que l'IA/Humain s'améliore
            self.score -= 10.0
            return self.board.copy(), -10.0, False, False, {"legal_actions": legal_actions, "illegal_move": True}
            
        r, c = divmod(action, self.width)
        group = self._find_group(r, c)
        
        # 1. Destruction de la matrice
        for gr, gc in group:
            self.board[gr, gc] = 0
            
        # 2. Moteur Physique (Gravité)
        self._apply_gravity()
        
        # 3. Fonction de Récompense (Taille du groupe explosé au carré !)
        size = len(group)
        reward = float(size * size)
        self.score += reward
        
        # 4. Vérification d'état terminal
        new_legal = self.get_legal_actions()
        terminated = (len(new_legal) == 0)
        
        # (Bonus Clear Board pour encourager l'agent à jouer parfaitement)
        if terminated and np.all(self.board == 0):
            reward += 1000.0
            
        return self.board.copy(), reward, terminated, False, {"legal_actions": new_legal}
