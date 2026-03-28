import random
import numpy as np

class Player:
    """Interface de base pour créer un joueur capable d'interagir avec l'Env."""
    def get_action(self, observation: np.ndarray, legal_actions: list) -> int:
        raise NotImplementedError("Doit être implémenté par la classe enfant")

class RandomPlayer(Player):
    """Joue aléatoirement avec masking pur (pioche uniquement dans actions légales)."""
    def get_action(self, observation: np.ndarray, legal_actions: list) -> int:
        return random.choice(legal_actions)

class HumanPlayerConsole(Player):
    """Terminal fallback pour vérifier si la GUI pose problème."""
    def get_action(self, observation: np.ndarray, legal_actions: list) -> int:
        print("\nVotre tour !")
        while True:
            try:
                move = int(input(f"Choisissez une colonne parmi {legal_actions}: "))
                if move in legal_actions:
                    return move
                print("Action illégale. Veuillez choisir dans la liste.")
            except ValueError:
                print("Entrez un numéro valide.")
