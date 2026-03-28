import time
from core.environment import ConnectFourEnv
from core.player import RandomPlayer

def run_simulation(num_games=10000):
    """
    Lance un grand nombre de parties entre 2 agents aléatoires pures afin 
    de calculer la vitesse globale du moteur Numpy de l'environnement python.
    Cette métrique est cruciale avant d'injecter du RL.
    """
    env = ConnectFourEnv()
    player = RandomPlayer()
    
    start_time = time.perf_counter()
    
    for _ in range(num_games):
        env.reset()
        done = False
        while not done:
            action = player.get_action(None, env.get_legal_actions())
            _, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
    end_time = time.perf_counter()
    
    elapsed = end_time - start_time
    games_per_sec = num_games / elapsed
    
    print(f"--- Benchmark Connect Four ---")
    print(f"Total parties jouées : {num_games}")
    print(f"Temps écoulé        : {elapsed:.3f} secondes")
    print(f"Vitesse             : {games_per_sec:.2f} parties/seconde")
    
    # Rendu final optionnel pour voir l'état à la fin de l'itération
    print("\nDernier plateau simulé :")
    print(env.game.board)

if __name__ == "__main__":
    print("Démarrage de la simulation Random vs Random...")
    run_simulation(15000)
