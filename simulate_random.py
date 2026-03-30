import time
import numpy as np
import os

os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"

from core.player import RandomPlayer
from core.envs.line_world import LineWorldEnv
from core.envs.grid_world import GridWorldEnv
from core.envs.tic_tac_toe import TicTacToeEnv
from core.envs.colorpop import ColorPopEnv

def benchmark_env(env, env_name, num_episodes=1000):
    print(f"\n" + "="*60)
    print(f"Début Benchmark Physique : {env_name} ({num_episodes} parties)...")
    print("="*60)
    
    agent = RandomPlayer()
    
    total_score = 0
    start_time = time.time()
    
    for ep in range(num_episodes):
        obs, info = env.reset()
        done = False
        ep_reward = 0
        
        while not done:
            # Gestion des actions légales si le masque existe
            legal_actions = info.get("legal_actions", None)
            
            # Action random en fonction de l'espace ou du masque légal
            if legal_actions is not None and len(legal_actions) > 0:
                action = np.random.choice(legal_actions)
            else:
                action = env.action_space.sample()
                
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            done = terminated or truncated
            
        total_score += ep_reward
        
    end_time = time.time()
    elapsed_time = end_time - start_time
    rps = num_episodes / elapsed_time if elapsed_time > 0 else 0
    avg_score = total_score / num_episodes
    
    print(f"--- MÉTRIQUES DU RENDU INTERMÉDIAIRE ---")
    print(f"Environnement évalué : {env_name}")
    print(f"Total parties simulées : {num_episodes}")
    print(f"Score Moyen Stochastique : {avg_score:.2f} Pts")
    print(f"Temps de CPU écoulé    : {elapsed_time:.3f} s")
    print(f"Moteur RPS (Rounds/s)  : {rps:.2f} Parties complètes / seconde")
    print("="*60)

if __name__ == "__main__":
    print("LANCEMENT DES BENCHMARKS SUR TOUS LES ENVIRONNEMENTS (1000 Parties chacun)")
    # Benchmark 1: Line World
    benchmark_env(LineWorldEnv(size=7), "Line World (Test 1D)", num_episodes=1000)
    
    # Benchmark 2: Grid World
    benchmark_env(GridWorldEnv(size=4), "Grid World (Test 2D)", num_episodes=1000)
    
    # Benchmark 3: Tic-Tac-Toe
    benchmark_env(TicTacToeEnv(), "Tic-Tac-Toe (Test Multi-Agent)", num_episodes=1000)
    
    # Benchmark 4: ColorPop Solo (Jeu Principal)
    benchmark_env(ColorPopEnv(width=10, height=10, num_colors=4), "ColorPop Solo (Le Jeu Principal)", num_episodes=1000)
