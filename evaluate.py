import sys
import numpy as np
from stable_baselines3 import PPO, DQN
from core.environment import ConnectFourEnv
from core.player import RandomPlayer, Player

class SB3Player(Player):
    """Wrapper standardisé pour utiliser l'inférence (predict) d'un modèle SB3."""
    def __init__(self, model):
        self.model = model
        
    def get_action(self, observation: np.ndarray, legal_actions: list) -> int:
        action, _ = self.model.predict(observation, deterministic=True)
        return int(action)

def run_arena(player_1_name: str, player_2_name: str, player_1, player_2, num_games=1000):
    """
    Simulateur de match de Gala ultra-rapide entre Player 1 et Player 2.
    """
    env = ConnectFourEnv()
    wins_p1 = 0
    wins_p2 = 0
    draws = 0
    errors_p1 = 0
    errors_p2 = 0

    print(f"\n[ARENA] Lancement de {num_games} matchs : {player_1_name} (Rouge) vs {player_2_name} (Jaune)")

    for i in range(num_games):
        obs, _ = env.reset()
        done = False
        
        while not done:
            total_pieces = len(env.game.board.nonzero()[0])
            is_p1_turn = (total_pieces % 2 == 0)

            legal_actions = env.get_legal_actions()
            if len(legal_actions) == 0:
                break
                
            if is_p1_turn:
                # Obtenir l'action (notre wrapper ne gere pas nativement le masking,
                # c'est pour s'assurer que notre Reward Shaping a fait son travail !)
                action = player_1.get_action(obs, legal_actions)
            else:
                # NB: Même chose, l'observation est toujours passée du point de vue
                # canonique du joueur grace à l'Architecture robuste créée.
                action = player_2.get_action(obs, legal_actions)

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            if done:
                if reward > 0:
                    # R1Gagné => Victoire de celui dont c'était le tour
                    if is_p1_turn: wins_p1 += 1
                    else: wins_p2 += 1
                elif info.get("illegal_move", False):
                    # Suicide d'action => Victoire immédiate de l'opposant pacifique
                    if is_p1_turn:
                        errors_p1 += 1
                        wins_p2 += 1
                    else:
                        errors_p2 += 1
                        wins_p1 += 1
                else:
                    draws += 1

    # Imprimer métriques
    print("-" * 50)
    print(f"Bilan Match : {player_1_name} ({wins_p1}) | {player_2_name} ({wins_p2}) | Nuls ({draws})")
    print(f"WR {player_1_name}: {(wins_p1/num_games)*100:.1f}%  (Défauts Masking: {errors_p1})")
    print(f"WR {player_2_name}: {(wins_p2/num_games)*100:.1f}%  (Défauts Masking: {errors_p2})")
    print("-" * 50)

def main():
    # 1. Chargement des modèles
    try:
        ppo_model = PPO.load("ppo_connect_four_model.zip")
        ppo_player = SB3Player(ppo_model)
    except Exception: ppo_player = None

    try:
        dqn_model = DQN.load("dqn_connect_four_model.zip")
        dqn_player = SB3Player(dqn_model)
    except Exception: dqn_player = None

    random_player = RandomPlayer()

    print("=================== ARENA DRL ===================")
    
    # 2. Le Matchmaking
    if ppo_player:
        run_arena("Algorithme PPO", "Agent Random", ppo_player, random_player, 1000)
    
    if dqn_player:
        run_arena("Algorithme DQN", "Agent Random", dqn_player, random_player, 1000)
        
    if ppo_player and dqn_player:
        # Le Test Ultime (A la fois J1 et J2 pour la parité)
        run_arena("PPO DRL", "DQN DRL", ppo_player, dqn_player, 1000)
        run_arena("DQN DRL", "PPO DRL", dqn_player, ppo_player, 1000)
    
    print("\n[ARENA] Tournois terminés. Utilisez ces Data pour vos slides de Rapport !")

if __name__ == "__main__":
    main()
