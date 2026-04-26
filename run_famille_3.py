"""Famille 3 : DeepMind (ExpertApprentice, AlphaZero, MuZero, MuZero Stochastique)"""
import os, sys

from core.envs.line_world import LineWorldEnv
from core.envs.grid_world import GridWorldEnv
from core.envs.tic_tac_toe import TicTacToeEnv
from core.envs.colorpop import ColorPopEnv

from core.algorithms.alpha_mu_zero import AlphaZeroAgent, ExpertApprenticeAgent, MuZeroAgent, MuZeroStochastiqueAgent

from utils.benchmark import run_training_campaign

EPOCHS = 25000

environments = [
    ("LineWorld", LineWorldEnv, {'size': 5}, 5, 2),
    ("GridWorld", GridWorldEnv, {'size': 5}, 25, 4),
    ("TicTacToe", TicTacToeEnv, {}, 9, 9),
    ("ColorPop", ColorPopEnv, {'width': 10, 'height': 10, 'num_colors': 4}, 101, 100)
]

print("\n=== 🧬 FAMILLE 3 : DEEPMIND (4 agents x 4 envs) ===\n")

for env_name, env_class, env_kwargs, state_size, action_size in environments:
    print(f"\n{'='*50}")
    print(f" 🎮 {env_name} — Famille 3")
    print(f"{'='*50}")
    
    run_training_campaign(f"{env_name}_Expert_Apprentice", ExpertApprenticeAgent(state_size, action_size), env_class, env_kwargs, EPOCHS, env_name)
    run_training_campaign(f"{env_name}_Mini_AlphaZero", AlphaZeroAgent(state_size, action_size), env_class, env_kwargs, EPOCHS, env_name)
    run_training_campaign(f"{env_name}_Mini_MuZero", MuZeroAgent(state_size, action_size), env_class, env_kwargs, EPOCHS, env_name)
    run_training_campaign(f"{env_name}_MuZero_Stochastique", MuZeroStochastiqueAgent(state_size, action_size), env_class, env_kwargs, EPOCHS, env_name)

print("\n✅✅✅ FAMILLE 3 TERMINÉE ✅✅✅")
