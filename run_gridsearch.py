"""Grid Search des Hyperparamètres sur 3 Agents Représentatifs"""
import os, sys

from core.envs.line_world import LineWorldEnv
from core.envs.grid_world import GridWorldEnv
from core.envs.tic_tac_toe import TicTacToeEnv
from core.envs.colorpop import ColorPopEnv

from core.algorithms.dqn import DQNAgent
from core.algorithms.ppo import PPOAgent
from core.algorithms.alpha_mu_zero import AlphaZeroAgent

from utils.benchmark import run_training_campaign

# 1000 epochs pour évaluer rapidement l'efficacité des paramètres
EPOCHS = 1000

environments = [
    ("LineWorld", LineWorldEnv, {'size': 5}, 5, 2),
    ("GridWorld", GridWorldEnv, {'size': 5}, 25, 4),
    ("TicTacToe", TicTacToeEnv, {}, 9, 9),
    ("ColorPop", ColorPopEnv, {'width': 10, 'height': 10, 'num_colors': 4}, 101, 100)
]

learning_rates = [0.01, 0.001, 0.0001]
gammas = [0.99, 0.90, 0.50]

print("\n=======================================================")
print(" 🔬 GRID SEARCH : OPTIMISATION DES HYPERPARAMÈTRES")
print("=======================================================\n")

for env_name, env_class, env_kwargs, state_size, action_size in environments:
    print(f"\n{'='*50}")
    print(f" 🎮 ENVIRONNEMENT : {env_name}")
    print(f"{'='*50}")
    
    # 1. Test DQN et PPO (Ils utilisent LR + Gamma)
    for lr in learning_rates:
        for gamma in gammas:
            print(f"\n--- Test Paramètres : LR = {lr} | Gamma = {gamma} ---")
            
            # DQN
            dqn_name = f"{env_name}_DQN_LR_{lr}_G_{gamma}"
            run_training_campaign(dqn_name, DQNAgent(state_size, action_size, lr=lr, gamma=gamma), env_class, env_kwargs, EPOCHS, env_name, eval_episodes=20)

            # PPO
            ppo_name = f"{env_name}_PPO_LR_{lr}_G_{gamma}"
            run_training_campaign(ppo_name, PPOAgent(state_size, action_size, lr=lr, gamma=gamma), env_class, env_kwargs, EPOCHS, env_name, eval_episodes=20)

    # 2. Test AlphaZero (N'utilise que le LR, pas de Gamma classique)
    for lr in learning_rates:
        print(f"\n--- Test Paramètres : LR = {lr} (AlphaZero) ---")
        az_name = f"{env_name}_AlphaZero_LR_{lr}"
        run_training_campaign(az_name, AlphaZeroAgent(state_size, action_size, lr=lr), env_class, env_kwargs, EPOCHS, env_name, eval_episodes=20)

print("\n✅✅✅ GRID SEARCH TERMINÉ AVEC SUCCÈS ✅✅✅")
