import sys
import numpy as np

# Masquage du message promotionnel de Pygame dans la console
import os
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"

from core.envs.line_world import LineWorldEnv
from core.envs.grid_world import GridWorldEnv
from core.envs.tic_tac_toe import TicTacToeEnv

def play_line_world():
    env = LineWorldEnv(size=7)
    obs, _ = env.reset()
    done = False
    print("\n" + "="*40)
    print(" JEU : LINE WORLD (1D)")
    print("="*40)
    print("But : Atteindre l'extrémité droite 'X'.")
    print("L'agent (Vous) est symbolisé par 'O'.\n")
    
    while not done:
        grid = ['_'] * env.size
        grid[env.size-1] = 'X' # Représentation du but
        
        # Afficher la position de l'agent
        if obs < env.size - 1:
            grid[obs] = 'O'
            
        print("Plateau : [" + "".join(grid) + "]")
        action = input("Action (0=Gauche, 1=Droite, q=Quitter) : ")
        
        if action.lower() == 'q': return
        if action in ['0', '1']:
            obs, reward, terminated, truncated, _ = env.step(int(action))
            done = terminated or truncated
            print(f" -> (Moteur Gym) Reward reçu: {reward}")
        else:
            print("Action invalide.")
            
    print("\n Gagné ! Vous avez atteint la fin de la ligne.\n")

def play_grid_world():
    env = GridWorldEnv(size=4)
    obs, _ = env.reset()
    done = False
    print("\n" + "="*40)
    print("  JEU : GRID WORLD (2D)")
    print("="*40)
    print("But : Atteindre le coin inférieur droit symbolisé par 'X'.")
    print("L'agent (Vous) est symbolisé par 'O'.\n")
    
    while not done:
        print("-" * (env.size * 2 + 1))
        for r in range(env.size):
            row = []
            for c in range(env.size):
                if r == obs[0] and c == obs[1]: row.append("O")
                elif r == env.goal[0] and c == env.goal[1]: row.append("X")
                else: row.append(".")
            print(" " + " ".join(row))
        print("-" * (env.size * 2 + 1))
        
        action = input("Action (0=Haut, 1=Bas, 2=Gauche, 3=Droite, q=Quitter) : ")
        if action.lower() == 'q': return
        if action in ['0', '1', '2', '3']:
            obs, reward, terminated, truncated, _ = env.step(int(action))
            done = terminated or truncated
            print(f" -> (Moteur Gym) Reward reçu: {reward}")
        else:
            print("Action invalide.")
            
    print("\n Gagné ! Sortie du labyrinthe 2D atteinte avec succès.\n")

def play_tic_tac_toe():
    env = TicTacToeEnv()
    obs, info = env.reset()
    done = False
    print("\n" + "="*40)
    print(" 🎮 JEU : TIC-TAC-TOE (Multi-Agents)")
    print("="*40)
    print("Grille allant de 0 à 8. (X = Joueur 1, O = Joueur 2)")
    print("Le Moteur Gym s'inverse canoniquement à chaque étape pour les I.A.\n")
    
    # Conservation de la vraie grille globale pour les yeux humains
    real_board = np.zeros((3, 3), dtype=np.int8)
    real_player = 1
    
    while not done:
        print("Plateau de jeu Actuel :")
        for r in range(3):
            row = []
            for c in range(3):
                val = real_board[r, c]
                if val == 1: row.append(" X ")
                elif val == -1: row.append(" O ")
                else: row.append(f" {r*3+c} ")
            print("|" + "|".join(row) + "|")
        
        # Récupération des actions légales (les cases libres)
        legal = [i for i, v in enumerate(real_board.flatten()) if v == 0]
        print(f"Actions légales (Masque) : {legal}")
        
        action = input(f"Tour du joueur {'X' if real_player == 1 else 'O'} (q=Quitter) : ")
        if action.lower() == 'q': return
        
        try:
            a = int(action)
            if a in legal:
                # Appliquer le step Gym
                obs, reward, terminated, truncated, info = env.step(a)
                done = terminated or truncated
                
                # Sync de l'affichage avec le coup
                row, col = divmod(a, 3)
                real_board[row, col] = real_player
                
                if done:
                    if reward == 1.0:
                        print(f"\n Victoire écrasante du joueur {'X' if real_player == 1 else 'O'} !!")
                    else:
                        print("\n Match Nul. L'espace s'est épuisé.")
                
                # Switch de joueur humain
                real_player *= -1
            else:
                print("Action invalide (case déjà occupée). Oublie pas le Masking !")
        except ValueError:
            print("Veuillez entrer un chiffre de coordonnée valide.")
            
    print("--- Fin de la session Tic-Tac-Toe ---\n")

def main_menu():

    while True:
        print("\n=== SÉLECTEUR D'ENVIRONNEMENTS (JALON 1) ===")
        print("[1]   Jouer à LineWorld (Test 1D)")
        print("[2]   Jouer à GridWorld (Test 2D)")
        print("[3]   Jouer à Tic-Tac-Toe (Multi-Agent)")
        print("[4]  Jouer au Jeu Principal (ColorPop Pygame)")
        print("[0] Quitter le programme")
        
        choix = input("\n> Choisissez l'environnement à tester (0-4) : ")
        
        if choix == '1':
            play_line_world()
        elif choix == '2':
            play_grid_world()
        elif choix == '3':
            play_tic_tac_toe()
        elif choix == '4':
            print("\n[MOTEUR GYM] Lancement de ColorPop via la surcouche UI PyGame...")
            import play_human
            play_human.main()
        elif choix == '0':
            print("Extinction des moteurs. Bonne soutenance !")
            sys.exit(0)
        else:
            print(" Commande invalide. Tapez un chiffre du menu.")

if __name__ == "__main__":
    main_menu()
