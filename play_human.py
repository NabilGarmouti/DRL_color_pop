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
    
    models_dir = "docs/results/ColorPop/models"
    
    # Vérification de sécurité si le dossier n'existe pas encore
    if not os.path.exists(models_dir):
        print(f"[ERREUR] Le dossier {models_dir} n'existe pas. Les agents n'ont pas encore fini leur entraînement sur ColorPop.")
        available_models = []
    else:
        available_models = [f for f in os.listdir(models_dir) if f.endswith(".pt") and "ColorPop" in f]
    
    agent = RandomPlayer()
    is_dqn = False
    
    if available_models:
        print("\n=== CHOIX DU CERVEAU DE L'I.A ===")
        for i, m in enumerate(available_models):
            print(f"[{i+1}] {m}")
        print("[0] Jouer contre un Random (I.A stupide)")
        
        choix = input("\n> Contre quel modèle voulez-vous jouer ? (0 pour Random) : ")
        if choix != '0' and choix.isdigit() and 1 <= int(choix) <= len(available_models):
            selected_model = available_models[int(choix)-1]
            model_path = os.path.join(models_dir, selected_model)
            
            try:
                # Instanciation dynamique selon le nom du fichier
                state_size = (env.width*env.height) + 1 # POMDP resolu
                action_size = env.width*env.height
                
                if "DQN" in selected_model:
                    from core.algorithms.advanced_dqn import DoubleDQNAgent, DDQNWithReplayAgent, DDQNWithPERAgent
                    from core.algorithms.dqn import DQNAgent
                    if "Double_DQN" in selected_model: agent = DoubleDQNAgent(state_size, action_size)
                    elif "DDQN_Replay" in selected_model: agent = DDQNWithReplayAgent(state_size, action_size)
                    elif "DDQN_PER" in selected_model: agent = DDQNWithPERAgent(state_size, action_size)
                    else: agent = DQNAgent(state_size, action_size)
                    
                    agent.q_network.load_state_dict(torch.load(model_path, map_location=agent.device, weights_only=True))
                    agent.epsilon = 0.0
                    
                elif "PPO" in selected_model:
                    from core.algorithms.ppo import PPOAgent
                    agent = PPOAgent(state_size, action_size)
                    agent.network.load_state_dict(torch.load(model_path, map_location=agent.device, weights_only=True))
                    
                elif "REINFORCE" in selected_model:
                    from core.algorithms.reinforce import ReinforceAgent, ReinforceBaselineAgent, ActorCriticAgent
                    if "ActorCritic" in selected_model:
                        agent = ActorCriticAgent(state_size, action_size)
                        agent.actor.load_state_dict(torch.load(model_path, map_location=agent.device, weights_only=True))
                    elif "MeanBaseline" in selected_model:
                        agent = ReinforceBaselineAgent(state_size, action_size)
                        agent.network.load_state_dict(torch.load(model_path, map_location=agent.device, weights_only=True))
                    else:
                        agent = ReinforceAgent(state_size, action_size)
                        agent.network.load_state_dict(torch.load(model_path, map_location=agent.device, weights_only=True))
                
                is_dqn = True # Flag pour utiliser l'interface tensorielle
                print(f"\n[INFO] Modèle neuronal {selected_model} chargé et prêt au combat !")
            except Exception as e:
                print(f"[ERREUR] Impossible de charger {selected_model}: {e}. Basculement sur Random.")
                agent = RandomPlayer()
                is_dqn = False
    else:
        print("\n[INFO] Aucun poids neuronal détecté dans docs/models. Basculement vers l'Agent Aléatoire.")
        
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
