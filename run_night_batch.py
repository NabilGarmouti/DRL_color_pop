import os
import sys
import csv
import copy

# Environnements
from core.envs.line_world import LineWorldEnv
from core.envs.grid_world import GridWorldEnv
from core.envs.tic_tac_toe import TicTacToeEnv
from core.envs.colorpop import ColorPopEnv

# Famille 1
from core.algorithms.dqn import DQNAgent
from core.algorithms.advanced_dqn import DoubleDQNAgent, DDQNWithReplayAgent, DDQNWithPERAgent
# Famille 2
from core.algorithms.reinforce import ReinforceAgent, ReinforceBaselineAgent, ActorCriticAgent
from core.algorithms.ppo import PPOAgent
# Famille 3
from core.algorithms.alpha_mu_zero import AlphaZeroAgent, ExpertApprenticeAgent, MuZeroAgent, MuZeroStochastiqueAgent
from core.algorithms.mcts import MCTSAgent, RandomRolloutAgent
from core.algorithms.q_learning import QLearningAgent
from core.player import RandomPlayer

from utils.benchmark import run_training_campaign, evaluate_agent

def evaluate_heuristic_agents(env_name, env_class, env_kwargs):
    """Lance de VRAIES parties pour MCTS et RandomRollout (nombre réduit car lent)."""
    print(f"\n >>> Famille 4 : Heuristiques Pures ({env_name})")
    
    base_dir = f"docs/results/{env_name}"
    metrics_dir = os.path.join(base_dir, "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    
    # Configuration Dynamique (ColorPop est trop massif pour beaucoup de simulations)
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
            
        print(f" > {full_name} | Score: {metrics['avg_score']:.2f} | Tps: {metrics['avg_time_ms']:.2f}ms | Long: {metrics['avg_length']:.1f}")
        print(f"✅ {full_name} terminé → {csv_path}")

def main():
    print("\n=======================================================")
    print(" 🌙 MODE NUIT : LANCEMENT DU BATCH INTÉGRAL")
    print("=======================================================\n")
    print("Ce script va automatiquement entraîner les 12 I.A Neurales sur les 4 Environnements.")
    print("Les heuristiques (MCTS/RandomRollout) seront évaluées avec de vraies parties.\n")
    
    # MODE NUIT INTENSIF : 100 000 epochs pour permettre aux agents complexes (MuZero) d'apprendre
    EPOCHS = 100000
    
    environments = [
        ("LineWorld", LineWorldEnv, {'size': 5}, 5, 2),
        ("GridWorld", GridWorldEnv, {'size': 5}, 25, 4),
        ("TicTacToe", TicTacToeEnv, {}, 9, 9),
        ("ColorPop", ColorPopEnv, {'width': 10, 'height': 10, 'num_colors': 4}, 101, 100)
    ]
    
    for env_name, env_class, env_kwargs, state_size, action_size in environments:
        print(f"\n\n{'='*60}")
        print(f" 🎮 DÉMARRAGE DU MONDE : {env_name}")
        print(f"{'='*60}")
        
        # --- FAMILLE 1 : Value-Based ---
        print(f"\n >>> Famille 1 : Value-Based ({env_name})")
        run_training_campaign(f"{env_name}_TabularQLearning", QLearningAgent(action_size=action_size), env_class, env_kwargs, EPOCHS, env_name)
        run_training_campaign(f"{env_name}_DQN", DQNAgent(state_size, action_size), env_class, env_kwargs, EPOCHS, env_name)
        run_training_campaign(f"{env_name}_Double_DQN", DoubleDQNAgent(state_size, action_size), env_class, env_kwargs, EPOCHS, env_name)
        run_training_campaign(f"{env_name}_DDQN_Replay", DDQNWithReplayAgent(state_size, action_size), env_class, env_kwargs, EPOCHS, env_name)
        run_training_campaign(f"{env_name}_DDQN_PER", DDQNWithPERAgent(state_size, action_size), env_class, env_kwargs, EPOCHS, env_name)
        
        # --- FAMILLE 2 : Policy-Based ---
        print(f"\n >>> Famille 2 : Policy-Based ({env_name})")
        run_training_campaign(f"{env_name}_REINFORCE_Vanilla", ReinforceAgent(state_size, action_size), env_class, env_kwargs, EPOCHS, env_name)
        run_training_campaign(f"{env_name}_REINFORCE_MeanBaseline", ReinforceBaselineAgent(state_size, action_size), env_class, env_kwargs, EPOCHS, env_name)
        run_training_campaign(f"{env_name}_REINFORCE_ActorCritic", ActorCriticAgent(state_size, action_size), env_class, env_kwargs, EPOCHS, env_name)
        run_training_campaign(f"{env_name}_PPO_ActorCritic", PPOAgent(state_size, action_size), env_class, env_kwargs, EPOCHS, env_name)
        
        # --- FAMILLE 3 : DeepMind ---
        print(f"\n >>> Famille 3 : DeepMind ({env_name})")
        run_training_campaign(f"{env_name}_Expert_Apprentice", ExpertApprenticeAgent(state_size, action_size), env_class, env_kwargs, EPOCHS, env_name)
        run_training_campaign(f"{env_name}_Mini_AlphaZero", AlphaZeroAgent(state_size, action_size), env_class, env_kwargs, EPOCHS, env_name)
        run_training_campaign(f"{env_name}_Mini_MuZero", MuZeroAgent(state_size, action_size), env_class, env_kwargs, EPOCHS, env_name)
        run_training_campaign(f"{env_name}_MuZero_Stochastique", MuZeroStochastiqueAgent(state_size, action_size), env_class, env_kwargs, EPOCHS, env_name)
        
        # --- FAMILLE 4 : Heuristiques (Vraies parties) ---
        evaluate_heuristic_agents(env_name, env_class, env_kwargs)
            
    print(f"\n\n{'='*60}")
    print("✅✅✅ BATCH TERMINÉ ! Résultats dans docs/results/ ✅✅✅")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
