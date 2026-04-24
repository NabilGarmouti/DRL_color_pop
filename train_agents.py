import os
import json
import numpy as np
import torch

from core.envs.line_world import LineWorldEnv
from core.envs.grid_world import GridWorldEnv
from core.envs.tic_tac_toe import TicTacToeEnv
from core.envs.colorpop import ColorPopEnv

from core.algorithms.q_learning import QLearningAgent
from core.algorithms.dqn import DQNAgent
from core.algorithms.ppo import PPOAgent

# Dossiers de travail pour le rendu final
os.makedirs("docs/metrics_data", exist_ok=True)
os.makedirs("docs/models", exist_ok=True)

def train_qlearning(env_class, env_name, size=None, num_episodes=2000):
    if size: env = env_class(size=size)
    else: env = env_class()
    
    if isinstance(env, LineWorldEnv): action_size = 2
    elif isinstance(env, GridWorldEnv): action_size = 4
    elif isinstance(env, TicTacToeEnv): action_size = 9
        
    agent = QLearningAgent(action_size=action_size, epsilon_decay=0.999)
    history = []
    
    print(f"\n[Laboratoire Q-Learning] Démarrage sur {env_name}...")
    for ep in range(1, num_episodes+1):
        env.reset()
        state = env.encode_state()
        done = False
        ep_reward = 0
        
        while not done:
            legal = env.get_available_actions()
            if not legal: break
            
            action = agent.get_action(state, legal)
            _, reward, done, _ = env.step(action)
            
            next_state = env.encode_state()
            next_legal = env.get_available_actions()
            
            agent.train_step(state, action, reward, next_state, next_legal, done)
            state = next_state
            ep_reward += reward
            
        agent.decay_epsilon()
        history.append(float(ep_reward))
        
        if ep % 500 == 0:
            avg100 = np.mean(history[-100:])
            print(f" -> Épisode {ep}/{num_episodes} | Epsilon: {agent.epsilon:.2f} | Average Reward(100): {avg100:.3f}")
            
    with open(f"docs/metrics_data/{env_name}_qlearning.json", "w") as f:
        json.dump(history, f)
    print(f" > Entraînement {env_name} validé et loggé.")
    

def train_dqn_colorpop(num_episodes=500):
    env = ColorPopEnv(width=10, height=10, num_colors=4)
    state_size = (env.width * env.height) + 1 # +1 pour la couleur secrète
    action_size = env.width * env.height
    
    agent = DQNAgent(state_size=state_size, action_size=action_size, epsilon_decay=0.99)
    history = []
    
    print(f"\n[Laboratoire Deep Learning] Démarrage de l'agent DQN sur l'arène ColorPop...")
    for ep in range(1, num_episodes+1):
        env.reset()
        state = env.encode_state()
        done = False
        
        while not done:
            legal = env.get_available_actions()
            if not legal: break
            
            action = agent.get_action(state, legal)
            _, reward, done, _ = env.step(action)
            next_state = env.encode_state()
            next_legal = env.get_available_actions()
            
            agent.remember(state, action, reward, next_state, done, next_legal)
            agent.train_step()
            state = next_state
            
        agent.decay_epsilon()
        
        # Le métrique clef du ColorPop est la production brute de points (Compétence du réseau)
        gross_score = float(max(env.scores[1], env.scores[-1]))
        history.append(gross_score)
        
        if ep % 10 == 0:
            agent.update_target_network()
            
        if ep % 50 == 0:
            avg_score = np.mean(history[-50:])
            print(f" -> Épisode {ep}/{num_episodes} | Epsilon: {agent.epsilon:.2f} | Puissance Pts Moyen(50): {avg_score:.1f}")
            
    # Sauvegarde des Poids Moteurs (Fichier Binaire .PT)
    torch.save(agent.q_network.state_dict(), "docs/models/dqn_colorpop.pt")
    with open("docs/metrics_data/colorpop_dqn_scores.json", "w") as f:
        json.dump(history, f)
    print(" > Modèle Neuronal sauvegardé avec succès.")

def train_ppo_colorpop(num_episodes=500):
    env = ColorPopEnv(width=10, height=10, num_colors=4)
    state_size = env.width * env.height
    action_size = env.width * env.height
    
    agent = PPOAgent(state_size=state_size, action_size=action_size, update_every=512)
    history = []
    
    print(f"\n[Laboratoire Deep Learning] Démarrage de l'agent PPO (Actor-Critic) sur ColorPop...")
    for ep in range(1, num_episodes+1):
        env.reset()
        state = env.encode_state()
        done = False
        
        while not done:
            legal = env.get_available_actions()
            if not legal: break
            
            action = agent.get_action(state, legal)
            _, reward, done, _ = env.step(action)
            next_state = env.encode_state()
            next_legal = env.get_available_actions()
            
            agent.remember(state, action, reward, next_state, done, next_legal)
            agent.train_step() # Le PPO bufferise puis calcule ses loss PPO quand il a 512 coups
            state = next_state
            
        gross_score = float(max(env.scores[1], env.scores[-1]))
        history.append(gross_score)
            
        if ep % 50 == 0:
            avg_score = np.mean(history[-50:])
            print(f" -> Épisode {ep}/{num_episodes} | Pts Moyen(50): {avg_score:.1f}")
            
    torch.save(agent.network.state_dict(), "docs/models/ppo_colorpop.pt")
    with open("docs/metrics_data/colorpop_ppo_scores.json", "w") as f:
        json.dump(history, f)
    print(" > Cerveau PPO sauvegardé !")

if __name__ == "__main__":
    print("====== DRL PIPELINE : LANCEMENT DES APPRENTISSAGES 100% MAISON ======\n")
    train_qlearning(LineWorldEnv, "LineWorld")
    train_qlearning(GridWorldEnv, "GridWorld")
    train_qlearning(TicTacToeEnv, "TicTacToe")
    train_dqn_colorpop()
    train_ppo_colorpop()
    print("\n====== FIN DE LA PHASE D'APPRENTISSAGE ======")
