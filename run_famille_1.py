"""Famille 1 : Value-Based (TabularQLearning, DQN, Double DQN, DDQN Replay, DDQN PER)"""
import os, sys

from core.envs.line_world import LineWorldEnv
from core.envs.grid_world import GridWorldEnv
from core.envs.tic_tac_toe import TicTacToeEnv
from core.envs.colorpop import ColorPopEnv

from core.algorithms.q_learning import QLearningAgent
from core.algorithms.dqn import DQNAgent
from core.algorithms.advanced_dqn import DoubleDQNAgent, DDQNWithReplayAgent, DDQNWithPERAgent

from utils.benchmark import run_training_campaign

EPOCHS = 25000

environments = [
    ("LineWorld", LineWorldEnv, {'size': 5}, 5, 2),
    ("GridWorld", GridWorldEnv, {'size': 5}, 25, 4),
    ("TicTacToe", TicTacToeEnv, {}, 9, 9),
    ("ColorPop", ColorPopEnv, {'width': 10, 'height': 10, 'num_colors': 4}, 101, 100)
]

print("\n=== 🧠 FAMILLE 1 : VALUE-BASED (5 agents x 4 envs) ===\n")

for env_name, env_class, env_kwargs, state_size, action_size in environments:
    print(f"\n{'='*50}")
    print(f" 🎮 {env_name} — Famille 1")
    print(f"{'='*50}")
    
    run_training_campaign(f"{env_name}_TabularQLearning", QLearningAgent(action_size=action_size), env_class, env_kwargs, EPOCHS, env_name)
    run_training_campaign(f"{env_name}_DQN", DQNAgent(state_size, action_size), env_class, env_kwargs, EPOCHS, env_name)
    run_training_campaign(f"{env_name}_Double_DQN", DoubleDQNAgent(state_size, action_size), env_class, env_kwargs, EPOCHS, env_name)
    run_training_campaign(f"{env_name}_DDQN_Replay", DDQNWithReplayAgent(state_size, action_size), env_class, env_kwargs, EPOCHS, env_name)
    run_training_campaign(f"{env_name}_DDQN_PER", DDQNWithPERAgent(state_size, action_size), env_class, env_kwargs, EPOCHS, env_name)

print("\n✅✅✅ FAMILLE 1 TERMINÉE ✅✅✅")
