import numpy as np

class QLearningAgent:
    """
    Agent Q-Learning Tabulaire (Classic Reinforcement Learning).
    Idéal pour GridWorld, LineWorld et Tic-Tac-Toe.
    """
    def __init__(self, action_size=10, learning_rate=0.1, gamma=0.99, epsilon=1.0, epsilon_decay=0.999, epsilon_min=0.01):
        self.q_table = {}
        self.action_size = action_size
        self.lr = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
    def _get_q_values(self, state):
        # On traite le state formatté mathématiquement (le vecteur d'encodage) comme une clé
        state_key = str(state.tolist())
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.action_size)
        return self.q_table[state_key]
        
    def get_action(self, state, legal_actions, evaluate=False):
        if not legal_actions:
            return None
            
        # Stratégie Epsilon-Greedy (Exploration)
        if not evaluate and np.random.rand() < self.epsilon:
            return np.random.choice(legal_actions)
            
        q_values = self._get_q_values(state)
        
        # Filtre absolu : le réseau Q ne considère QUE les actions permises par notre moteur Phase 2
        legal_q_values = [q_values[a] for a in legal_actions]
        max_q = max(legal_q_values)
        
        # Résolution d'égalités en exploration (évite les boucles infinies de la policy max)
        best_actions = [a for a in legal_actions if q_values[a] == max_q]
        return np.random.choice(best_actions)
        
    def remember(self, state, action, reward, next_state, done, next_legal_actions):
        """Mémorise la transition pour le prochain train_step() sans arguments."""
        self.last_transition = (state, action, reward, next_state, next_legal_actions, done)
        
    def train_step(self):
        """Met à jour la Q-Table via la formule de Bellman, en utilisant la dernière transition mémorisée."""
        if not hasattr(self, 'last_transition'): return
        
        state, action, reward, next_state, next_legal_actions, done = self.last_transition
        q_values = self._get_q_values(state)
        
        if done or not next_legal_actions:
            target = reward
        else:
            next_q_values = self._get_q_values(next_state)
            max_next_q = max([next_q_values[a] for a in next_legal_actions])
            target = reward + self.gamma * max_next_q
            
        # Équation d'Update
        q_values[action] = q_values[action] + self.lr * (target - q_values[action])

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
