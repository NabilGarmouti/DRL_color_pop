from abc import ABC, abstractmethod

class Environment(ABC):
    """
    Contrat Absolu (Interface) régissant tous les jeux du projet.
    Remplace officiellement le framework Gymnasium externe pour un contrôle
    100% natif et adapté aux algorithmes self-play mutli-agents.
    """
    
    @abstractmethod
    def reset(self):
        """
        Réinitialise l'environnement pour une nouvelle partie.
        Doit retourner: (etat_initial, informations_supplementaires)
        """
        pass

    @abstractmethod
    def step(self, action):
        """
        Applique une action stricte à l'environnement.
        Les actions illégales doivent être bloquées directement sans pénalités abusives.
        Doit retourner: (nouvel_etat, recompense, est_termine, info_diverses)
        """
        pass

    @abstractmethod
    def get_available_actions(self):
        """
        Fournit le Masque d'Action.
        Retourne une liste ou un tenseur 1D des identifiants d'actions légales disponibles.
        """
        pass

    @abstractmethod
    def is_game_over(self):
        """
        Évalue mécaniquement si l'environnement a atteint un état terminal.
        Retourne: bool
        """
        pass

    @abstractmethod
    def encode_state(self):
        """
        Le Vecteur d'Encodage.
        Détruit la représentation sous forme de "grille" visuelle pour encoder l'écosystème
        sous forme d'un tenseur mathématique 1D (Feature Vector) prêt pour les I.A Neuronal.
        Retourne: numpy_array 1D
        """
        pass
        
    @abstractmethod
    def get_current_player(self):
        """
        Gère l'alternance multijoueurs (1 / -1).
        Indispensable pour le Morpion et le nouveau mode compétitif de ColorPop.
        Retourne: int
        """
        pass
