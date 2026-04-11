import pygame
import torch
import os
from core.envs.colorpop import ColorPopEnv
from ui.colorpop_gui import ColorPopGUI
from core.player import RandomPlayer
from core.algorithms.dqn import DQNAgent

def main():
    env = ColorPopEnv(width=10, height=10, num_colors=4)
    gui = ColorPopGUI(env)
    
    model_path = "docs/models/dqn_colorpop.pt"
    is_dqn = False
    try:
        if os.path.exists(model_path):
            print("\n[INFO] Cerveau Neural Deep Q-Network détecté ! L'IA est chargée et active.")
            agent = DQNAgent(state_size=env.width*env.height, action_size=env.width*env.height)
            agent.q_network.load_state_dict(torch.load(model_path, map_location=agent.device, weights_only=True))
            agent.epsilon = 0.0 # Force la tactique calculée (Désactive l'exploration)
            is_dqn = True
        else:
            raise FileNotFoundError
    except Exception as e:
        print("\n[INFO] Aucun poids DQN trouvé (ou erreur PyTorch). Basculement vers l'Agent Aléatoire (Random).")
        agent = RandomPlayer()
        is_dqn = False
        
    obs, _ = env.reset()
    gui.draw_board(obs, env.scores, env.current_player)
    done = False
    
    print("\n[JEU MULTI-JOUEUR ACTIF : VOUS (P1) vs IA (P2)]")
    
    while not done:
        # Coup de l'Ordinateur
        if env.current_player == -1:
            pygame.time.wait(700)
            if is_dqn:
                state_vec = env.encode_state()
                action = agent.get_action(state_vec, env.get_available_actions(), evaluate=True)
            else:
                action = agent.get_action(obs, env.get_available_actions())
        # Coup de l'Humain
        else:
            action = gui.handle_events()
            
        if action is not None:
            if action in env.get_available_actions():
                obs, reward, done, info = env.step(action)
                
                if done:
                    gui.draw_board(obs, env.scores, env.current_player)
                    print(f"\nPLATEAU ÉPUISÉ ! FIN DE LA BATAILLE.")
                    print(f"Vos points cumulés (P1) : {int(env.scores[1])}")
                    print(f"Points du Réseau  (P2)  : {int(env.scores[-1])}")
                    if env.scores[1] > env.scores[-1]: print(">> VICTOIRE : VOUS AVEZ BATTU LA MACHINE !")
                    elif env.scores[-1] > env.scores[1]: print(">> DÉFAITE : L'I.A NEURONALE A DOMINÉ LE BLUFF !")
                    else: print(">> ÉGALITÉ PARFAITE !")
                    break
                    
            gui.draw_board(obs, env.scores, env.current_player)
                
    pygame.time.wait(4000)
    pygame.quit()

if __name__ == "__main__":
    main()
