import time
from core.envs.colorpop import ColorPopEnv
from core.player import RandomPlayer

def run_simulation(num_games=1000):
    print("="*60)
    print(f"Début Benchmark Physique : Random Player ({num_games} parties)...")
    print("="*60)
    
    # Initiation de l'environnement standard 10x10 avec 4 couleurs.
    env = ColorPopEnv(width=10, height=10, num_colors=4)
    player = RandomPlayer()
    
    start_time = time.perf_counter()
    
    total_score = 0
    for _ in range(num_games):
        obs, info = env.reset()
        done = False
        while not done:
            legal_actions = info.get("legal_actions", [])
            action = player.get_action(obs, legal_actions)
            
            # Step Gym Std
            obs, float_reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
        total_score += env.score
            
    end_time = time.perf_counter()
    elapsed = end_time - start_time
    
    print("\n--- MÉTRIQUES DU RENDU INTERMÉDIAIRE ---")
    print(f"Total parties simulées : {num_games}")
    print(f"Score Moyen Stochastique : {total_score / num_games:.1f} Pts")
    print(f"Temps de CPU écoulé    : {elapsed:.3f} s")
    print(f"Moteur RPS (Rounds/s)  : {num_games / elapsed:.2f} Parties complètes / seconde")
    print("="*60)

if __name__ == "__main__":
    run_simulation(1000)
