"""Famille 2 : Policy-Based (REINFORCE Vanilla, REINFORCE Baseline, ActorCritic, PPO)"""
import os, sys

from core.envs.line_world import LineWorldEnv
from core.envs.grid_world import GridWorldEnv
from core.envs.tic_tac_toe import TicTacToeEnv
from core.envs.colorpop import ColorPopEnv

from core.algorithms.reinforce import ReinforceAgent, ReinforceBaselineAgent, ActorCriticAgent
from core.algorithms.ppo import PPOAgent

from utils.benchmark import run_training_campaign

EPOCHS = 25000

environments = [
    ("LineWorld", LineWorldEnv, {'size': 5}, 5, 2),
    ("GridWorld", GridWorldEnv, {'size': 5}, 25, 4),
    ("TicTacToe", TicTacToeEnv, {}, 9, 9),
    ("ColorPop", ColorPopEnv, {'width': 10, 'height': 10, 'num_colors': 4}, 101, 100)
]

print("\n=== 🎯 FAMILLE 2 : POLICY-BASED (4 agents x 4 envs) ===\n")

for env_name, env_class, env_kwargs, state_size, action_size in environments:
    print(f"\n{'='*50}")
    print(f" 🎮 {env_name} — Famille 2")
    print(f"{'='*50}")
    
    run_training_campaign(f"{env_name}_REINFORCE_Vanilla", ReinforceAgent(state_size, action_size), env_class, env_kwargs, EPOCHS, env_name)
    run_training_campaign(f"{env_name}_REINFORCE_MeanBaseline", ReinforceBaselineAgent(state_size, action_size), env_class, env_kwargs, EPOCHS, env_name)
    run_training_campaign(f"{env_name}_REINFORCE_ActorCritic", ActorCriticAgent(state_size, action_size), env_class, env_kwargs, EPOCHS, env_name)
    run_training_campaign(f"{env_name}_PPO_ActorCritic", PPOAgent(state_size, action_size), env_class, env_kwargs, EPOCHS, env_name)

print("\n✅✅✅ FAMILLE 2 TERMINÉE ✅✅✅")
