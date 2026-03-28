import pytest
from core.environment import ConnectFourEnv

def test_env_initialization():
    """Vérifie que le wrapper Env initialise correctement les types attendus."""
    env = ConnectFourEnv()
    obs, info = env.reset()
    assert obs.shape == (6, 7), "L'observation doit faire 6x7"
    assert env.current_player == 1, "Le joueur 1 doit commencer"

def test_step_valid_action():
    """Vérifie qu'un step valide met à jour l'observation canonique."""
    env = ConnectFourEnv()
    env.reset()
    
    # Le Joueur 1 (Joueur Actuel) joue un jeton dans la colonne 0
    obs, reward, terminated, truncated, info = env.step(0)
    
    assert not terminated
    assert reward == 0
    assert len(info['legal_actions']) == 7
    
    # TRÈS IMPORTANT: Vérification Canonique.
    # Dans la matrice MOTEUR, la pièce du bas à gauche est à '1'.
    # Mais 'obs' est l'observation vue par le prohain joueur (Le joueur 2, càd le -1).
    # Le joueur adverse voit TA pièce (le '1') d'une couleur d'ennemi ('-1').
    assert obs[5, 0] == -1, "La perspective canonique matricielle a échoué"

def test_step_invalid_action_masking():
    """Vérifie que l'environnement bloque les colonnes pleines et gère le Masking."""
    env = ConnectFourEnv()
    env.reset()
    
    # On remplit volontairement toute la colonne 0 (6 jetons)
    for _ in range(6):
        env.step(0)
        
    legal_actions = env.get_legal_actions()
    assert 0 not in legal_actions, "La colonne 0 devrait être masquée des actions légales"
    
    # Avec le Reward Shaping, une action illégale termine l'épisode et donne -10
    obs, reward, terminated, truncated, info = env.step(0)
    assert terminated == True, "L'action illégale doit arrêter l'épisode"
    assert reward == -10.0, "La pénalité doit être appliquée"
