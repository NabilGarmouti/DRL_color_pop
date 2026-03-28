import numpy as np
from core.game_logic import ConnectFourGame

def test_initial_board():
    """Vérifie l'initialisation correcte du plateau."""
    game = ConnectFourGame()
    assert np.all(game.board == 0), "Le plateau initial doit être vide (0)"
    assert game.rows == 6
    assert game.cols == 7

def test_drop_piece():
    """Vérifie que la gravité s'applique bien au pion (il tombe en bas)."""
    game = ConnectFourGame()
    row = game.get_next_open_row(0)
    assert row == 5, "Le premier jeton d'une colonne vide tombe tout en bas (index ligne 5)"
    game.drop_piece(row, 0, 1)
    assert game.board[5, 0] == 1, "Le jeton doit être placé correctement"
    
def test_horizontal_win():
    """Détecte une victoire horizontale sur la ligne du bas."""
    game = ConnectFourGame()
    for col in range(4):
        row = game.get_next_open_row(col)
        game.drop_piece(row, col, 1)
    assert game.check_win(1) == True, "Victoire horizontale non détectée"
    assert game.check_win(-1) == False, "Faux positif sur l'adversaire"

def test_vertical_win():
    """Détecte une victoire verticale dans la première colonne."""
    game = ConnectFourGame()
    for _ in range(4):
        row = game.get_next_open_row(0)
        game.drop_piece(row, 0, -1)
    assert game.check_win(-1) == True, "Victoire verticale non détectée"

def test_diagonal_win():
    """Détecte une victoire en diagonale."""
    game = ConnectFourGame()
    # On force une diagonale en hardcodant
    game.board[5, 0] = 1
    game.board[4, 1] = 1
    game.board[3, 2] = 1
    game.board[2, 3] = 1
    assert game.check_win(1) == True, "Victoire diagonale non détectée"
