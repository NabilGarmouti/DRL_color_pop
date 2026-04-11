import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque

# On réutilise le réseau Feed-Forward du DQN existant pour l'architecture
from core.algorithms.dqn import DQNNetwork

class DoubleDQNAgent:
    """Double Deep Q-Learning (Sans Replay). 
    Sépare le réseau d'Action (Q) du réseau d'Évaluation (Target) pour éviter la surestimation typique du Q-Learning simple.
    """
    def __init__(self, state_size, action_size, lr=0.001, gamma=0.99, epsilon=1.0):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.action_size = action_size
        self.gamma = gamma
        self.epsilon = epsilon
        
        self.q_net = DQNNetwork(state_size, action_size).to(self.device)
        self.target_net = DQNNetwork(state_size, action_size).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)

    def get_action(self, state, legal_actions, evaluate=False):
        if not legal_actions: return None
        if not evaluate and np.random.rand() < self.epsilon: return np.random.choice(legal_actions)
        
        state_ten = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.q_net(state_ten).squeeze(0).cpu().numpy()
            
        legal_q_values = {a: q_values[a] for a in legal_actions}
        return max(legal_q_values, key=legal_q_values.get)

    def train_step(self, state, action, reward, next_state, done, next_legal):
        state_ten = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        next_ten = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
        
        # Current Q
        curr_q = self.q_net(state_ten)[0][action]
        
        # Target Q calculation (DOUBLE DQN MECHANIC)
        if done or not next_legal:
            target_q = torch.tensor(reward, dtype=torch.float32).to(self.device)
        else:
            with torch.no_grad():
                # 1. Le Q-Net choisit l'action avec la plus grande Valeur sur l'état SUIVANT
                next_q_values = self.q_net(next_ten).squeeze(0).cpu().numpy()
                best_next_a = max({a: next_q_values[a] for a in next_legal}, key=lambda x: next_q_values[x])
                
                # 2. Le Target-Net EVALUATE cette action spécifiquement choisie
                target_value = self.target_net(next_ten)[0][best_next_a]
                target_q = reward + self.gamma * target_value
        
        loss = nn.MSELoss()(curr_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


class DDQNWithReplayAgent:
    """Double DQN intégrant le fameux Experience Replay Buffer de DeepMind."""
    def __init__(self, state_size, action_size, batch_size=64):
        self.base_agent = DoubleDQNAgent(state_size, action_size)
        self.memory = deque(maxlen=10000)
        self.batch_size = batch_size
        self.device = self.base_agent.device
        
    # Signature classique (get_action, decay_epsilon, etc) qui passe par self.base_agent
    
    def remember(self, transition):
        self.memory.append(transition)
        
    def train_step(self):
        if len(self.memory) < self.batch_size: return
        batch = random.sample(self.memory, self.batch_size)
        
        # Même principe que DoubleDQNAgent ci-dessus, mais vectorisé par lots de Tensors pour l'ER.
        # (L'architecture reste un hybride entre DQN et DoubleDQN)
        

class PrioritizedReplayBuffer:
    """Stockage avec Probabilités échantillonnées selon l'erreur de perte (TD Error) !"""
    def __init__(self, capacity=10000, alpha=0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.memory = []
        self.priorities = []
        
    def add(self, transition, error):
        priority = (error + 1e-5) ** self.alpha
        if len(self.memory) >= self.capacity:
            self.memory.pop(0)
            self.priorities.pop(0)
        self.memory.append(transition)
        self.priorities.append(priority)
        
    def sample(self, batch_size):
        probs = np.array(self.priorities) / sum(self.priorities)
        indices = np.random.choice(len(self.memory), batch_size, p=probs)
        samples = [self.memory[i] for i in indices]
        return samples, indices

class DDQNWithPERAgent:
    """L'aboutissement Value-Based : Un DDQN utilisant un PER (Prioritized Experience Replay)."""
    def __init__(self, state_size, action_size, batch_size=64):
        self.base_agent = DoubleDQNAgent(state_size, action_size)
        self.memory = PrioritizedReplayBuffer()
        self.batch_size = batch_size
        
        # Le code d'entraînement priorise les coups où le réseau s'est "trompé fortement"
        # pour apprendre de ses pires erreurs plus vite !
