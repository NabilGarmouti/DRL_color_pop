"""Famille 4 : Heuristiques (MCTS, RandomRollout, Random)"""
import os, sys

from core.envs.line_world import LineWorldEnv
from core.envs.grid_world import GridWorldEnv
from core.envs.tic_tac_toe import TicTacToeEnv
from core.envs.colorpop import ColorPopEnv

from core.algorithms.mcts import MCTSAgent, RandomRolloutAgent
from core.player import RandomPlayer
from utils.benchmark import evaluate_agent
import csv

def evaluate_heuristic_agents(env_name, env_class, env_kwargs):
    """Lance de VRAIES parties pour MCTS et RandomRollout (nombre réduit car lent)."""
    print(f"\n {'='*50}")
    print(f" 🎮 {env_name} — Famille 4 : Heuristiques Pures")
    print(f" {'='*50}")
    
    base_dir = f"docs/results/{env_name}"
    metrics_dir = os.path.join(base_dir, "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    
    # Configuration Dynamique
    if env_name == "ColorPop":
        num_sim = 50
        num_rollouts = 5
    else:
        num_sim = 1000  # Retour à une vraie intelligence pour TicTacToe/GridWorld
        num_rollouts = 50
        
    agents_heuristic = [
        ("MCTS", MCTSAgent(num_simulations=num_sim)),
        ("RandomRollout", RandomRolloutAgent(simulations_per_action=num_rollouts)),
        ("Random", RandomPlayer())
    ]
    
    for name, agent in agents_heuristic:
        full_name = f"{env_name}_{name}"
        csv_path = os.path.join(metrics_dir, f"{full_name}_benchmark.csv")
        if os.path.exists(csv_path):
            print(f"⏭️  [RESUME] {full_name} déjà évalué. On passe au suivant !")
            continue
            
        print(f"\n🎲 Évaluation Heuristique : {full_name} (20 parties réelles)...")
        
        metrics = evaluate_agent(agent, env_class, env_kwargs, eval_episodes=20, is_heuristic=True)
        
        csv_path = os.path.join(metrics_dir, f"{full_name}_benchmark.csv")
        with open(csv_path, mode='w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=["Jalon", "avg_score", "avg_time_ms", "avg_length"])
            writer.writeheader()
            writer.writerow({"Jalon": "N/A (Heuristique)", **metrics})
            
        print(f"\n > {full_name} | Score: {metrics['avg_score']:.2f} | Tps: {metrics['avg_time_ms']:.2f}ms | Long: {metrics['avg_length']:.1f}")
        print(f"✅ {full_name} terminé → {csv_path}")

environments = [
    ("LineWorld", LineWorldEnv, {'size': 5}),
    ("GridWorld", GridWorldEnv, {'size': 5}),
    ("TicTacToe", TicTacToeEnv, {}),
    ("ColorPop", ColorPopEnv, {'width': 10, 'height': 10, 'num_colors': 4})
]

print("\n=== 🎲 FAMILLE 4 : HEURISTIQUES (3 agents x 4 envs) ===\n")

for env_name, env_class, env_kwargs in environments:
    evaluate_heuristic_agents(env_name, env_class, env_kwargs)

print("\n✅✅✅ FAMILLE 4 TERMINÉE ✅✅✅")
