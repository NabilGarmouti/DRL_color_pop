import sys
import numpy as np

# Masquage du message promotionnel de Pygame dans la console
import os
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"

from core.envs.line_world import LineWorldEnv
from core.envs.grid_world import GridWorldEnv
from core.envs.tic_tac_toe import TicTacToeEnv
import ui.test_envs_gui as gui

def main_menu():

    while True:
        print("\n=== SÉLECTEUR D'ENVIRONNEMENTS (PHASE 3 - DRL EXPERT) ===")
        print("[1] Lancer LineWorld (Interface PyGame)")
        print("[2] Lancer GridWorld (Interface PyGame)")
        print("[3] Lancer Tic-Tac-Toe (Interface PyGame Multi-Joueurs Humain)")
        print("[4] Lancer ColorPop (Arène Finale Pytorch DQN/PPO)")
        print("[5] Lancer Tic-Tac-Toe (DÉMONSTRATION : Affronter l'Arbre MCTS Invincible !)")
        print("[0] Quitter le programme")
        
        choix = input("\n> Choisissez l'environnement à tester (0-5) : ")
        
        if choix == '1':
            env = LineWorldEnv(size=7)
            gui.draw_line_world(env)
        elif choix == '2':
            env = GridWorldEnv(size=5)
            gui.draw_grid_world(env)
        elif choix == '3':
            env = TicTacToeEnv()
            gui.draw_tic_tac_toe(env)
        elif choix == '4':
            print("\nLancement de ColorPop via la surcouche UI PyGame...")
            import play_human
            play_human.main()
        elif choix == '5':
            print("\n Génération d'un arbre MCTS à 1500 Noeuds d'exploration (UCT)...")
            env = TicTacToeEnv()
            gui.draw_tic_tac_toe_vs_mcts(env)
        elif choix == '0':
            print("Extinction des moteurs. Bye !")
            sys.exit(0)
        else:
            print(" Commande invalide. Tapez un chiffre du menu.")

if __name__ == "__main__":
    main_menu()
