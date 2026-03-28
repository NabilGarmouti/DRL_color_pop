import os
from stable_baselines3 import DQN
from stable_baselines3.common.env_checker import check_env
from core.environment import ConnectFourEnv

def train_agent():
    env = ConnectFourEnv()
    
    # 1. Vérification Gym classique
    print("Vérification de la compatibilité Gym de ConnectFourEnv (DQN)...")
    check_env(env, warn=True)

    log_dir = "./tensorboard_logs/"
    os.makedirs(log_dir, exist_ok=True)
    model_name = "dqn_connect_four_model"

    print("--- Démarrage de l'apprentissage DQN ---")
    
    # 2. Le choix du DQN
    # C'est un algorithme radicalement différent du PPO, qui se base 
    # mathématiquement sur les actions et l'estimation de leur valeur absolue (Q-Value).
    # buffer_size est crucial ici, c'est la "mémoire" du RN qu'il relit en boucle 
    # pour casser la corrélation entre les images de gameplay séquentiel.
    model = DQN("MlpPolicy", env, verbose=1, tensorboard_log=log_dir, buffer_size=100000, exploration_fraction=0.1)

    # 3. Entraînement
    # NB: 100 000 c'est dérisoire pour que le réseau soit imbattable, mais
    # assez pour le voir battre un agent aléatoire statistiquement.
    model.learn(total_timesteps=100000, tb_log_name="DQN")

    # 4. Sauvegarde
    model.save(model_name)
    print(f"\nEntraînement terminé ! Modèle enregistré sous {model_name}.zip")

if __name__ == "__main__":
    train_agent()
