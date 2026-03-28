import numpy as np

class ConnectFourGame:
    """
    Logique du moteur de jeu de base pour Puissance 4 (Connect Four).
    Cette classe gère l'état pur, la chute des pions, et la détection de victoire.
    Elle est complètement agnostique au DRL.
    """
    
    def __init__(self, rows=6, cols=7):
        self.rows = rows
        self.cols = cols
        # Le plateau est encodé par des -1, 0, et 1. 0 = vide.
        self.board = np.zeros((self.rows, self.cols), dtype=np.int8)

    def reset_board(self):
        """Réinitialise la grille à zéro."""
        self.board.fill(0)

    def is_valid_location(self, col: int) -> bool:
        """Vérifie s'il reste de la place dans la colonne."""
        return self.board[0, col] == 0

    def get_valid_locations(self) -> list:
        """Renvoie la liste des indices de colonnes non pleines."""
        return [c for c in range(self.cols) if self.board[0, c] == 0]

    def get_next_open_row(self, col: int) -> int:
        """Récupère l'index de la ligne où le pion va s'arrêter."""
        # On parcours de bas en haut
        for r in range(self.rows - 1, -1, -1):
            if self.board[r, col] == 0:
                return r
        return -1

    def drop_piece(self, row: int, col: int, piece: int):
        """Place le pion sur la grille."""
        self.board[row, col] = piece

    def check_win(self, piece: int) -> bool:
        """
        Détecte si le marqueur 'piece' (1 ou -1) aligne 4 éléments.
        Cette méthode couvre la vérification horizontale, verticale et des 2 diagonales.
        """
        # Vérification horizontale
        for c in range(self.cols - 3):
            for r in range(self.rows):
                if (self.board[r, c] == piece and
                    self.board[r, c+1] == piece and
                    self.board[r, c+2] == piece and
                    self.board[r, c+3] == piece):
                    return True

        # Vérification verticale
        for c in range(self.cols):
            for r in range(self.rows - 3):
                if (self.board[r, c] == piece and
                    self.board[r+1, c] == piece and
                    self.board[r+2, c] == piece and
                    self.board[r+3, c] == piece):
                    return True

        # Vérification diagonale droite (pente positive)
        for c in range(self.cols - 3):
            for r in range(self.rows - 3):
                if (self.board[r, c] == piece and
                    self.board[r+1, c+1] == piece and
                    self.board[r+2, c+2] == piece and
                    self.board[r+3, c+3] == piece):
                    return True

        # Vérification diagonale gauche (pente négative)
        for c in range(self.cols - 3):
            for r in range(3, self.rows):
                if (self.board[r, c] == piece and
                    self.board[r-1, c+1] == piece and
                    self.board[r-2, c+2] == piece and
                    self.board[r-3, c+3] == piece):
                    return True

        return False

    def is_draw(self) -> bool:
        """Verifie si toutes les cases supérieures sont remplies."""
        return len(self.get_valid_locations()) == 0
