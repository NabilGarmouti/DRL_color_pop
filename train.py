import os
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from core.environment import ConnectFourEnv

def train_agent():
    # 1. Instancier l'environnement Gymnasium
    env = ConnectFourEnv()
    
    # 2. Vérifier rigoureusement que l'environnement valide le contrat Gym 
    # (si il crash ici, ne jamais lancer model.learn).
    print("Vérification de la compatibilité Gym de ConnectFourEnv...")
    check_env(env, warn=True)
    print("✔ Environnement valide.\n")

    # 3. Paramétrage des dossiers
    log_dir = "./tensorboard_logs/"
    os.makedirs(log_dir, exist_ok=True)
    model_name = "ppo_connect_four_model"

    # 4. Définition du Modèle PPO avec politique de Perceptron Multicouche (MlpPolicy).
    # On spécifie le dossier tb_log_name pour TensorBoard
    print("--- Démarrage de l'apprentissage PPO ---")
    model = PPO("MlpPolicy", env, verbose=1, tensorboard_log=log_dir)

    # 5. Entraînement !
    # 100 000 timesteps est un strict minimum pour Connect Four. 
    # Idéalement plusieurs millions sont requis pour maitriser le jeu.
    model.learn(total_timesteps=100000, tb_log_name="PPO")

    # 6. Sauvegarde du cerveau
    model.save(model_name)
    print(f"\nEntraînement terminé ! Modèle enregistré sous {model_name}.zip")

    # Optionnel: Pour relancer TensorBoard faire dans le terminal:
    # tensorboard --logdir ./tensorboard_logs/

if __name__ == "__main__":
    train_agent()
