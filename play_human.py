import pygame
from core.environment import ConnectFourEnv
from core.player import RandomPlayer
from ui.simple_gui import PygameGUI

def run_human_vs_random():
    """Script démo permettant a un humain (Rouge) de jouer contre l'algo Random (Jaune)."""
    env = ConnectFourEnv()
    gui = PygameGUI()
    random_agent = RandomPlayer()
    
    env.reset()
    gui.draw_board(env.game.board)
    
    done = False
    reward = 0
    final_winner = None
    
    while not done:
        # Qui joue ? P1 (Humain) joue le premier. Total des pions = Parité.
        total_played_pieces = len(env.game.board.nonzero()[0])
        is_human_turn = (total_played_pieces % 2 == 0)
        
        legal_actions = env.get_legal_actions()
        if len(legal_actions) == 0:
            break
            
        if is_human_turn:
            while True:
                # Ask UI input loop
                action = gui.get_action_from_event()
                if action in legal_actions:
                    break
        else:
            # Tour IA aléatoire
            pygame.time.wait(500) # léger délai artificiel pour voir le coup random jouer
            action = random_agent.get_action(None, legal_actions)
            
        _, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        gui.draw_board(env.game.board)
        
        if done:
            if reward > 0:
                final_winner = "Vous (Rouge)" if is_human_turn else "Random (Jaune)"
                
    if final_winner:
        print(f"Game Over. Le vainqueur est {final_winner}.")
        gui.draw_win(final_winner)
    else:
        print("Game Over. Egalite totale.")
        gui.draw_draw()
        
    pygame.quit()

if __name__ == "__main__":
    run_human_vs_random()
