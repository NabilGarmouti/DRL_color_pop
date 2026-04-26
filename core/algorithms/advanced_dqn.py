import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque

from core.algorithms.dqn import DQNNetwork

class DoubleDQNAgent:
    """Double Deep Q-Learning (Sans Replay). 
    Sépare le réseau d'Action (Q) du réseau d'Évaluation (Target) pour éviter la surestimation.
    """
    def __init__(self, state_size, action_size, lr=0.001, gamma=0.99, epsilon=1.0, epsilon_decay=0.9995, epsilon_min=0.01):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.action_size = action_size
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        self.q_net = DQNNetwork(state_size, action_size).to(self.device)
        self.target_net = DQNNetwork(state_size, action_size).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)

    def update_target_network(self):
        self.target_net.load_state_dict(self.q_net.state_dict())

    def get_action(self, state, legal_actions, evaluate=False):
        if not legal_actions: return None
        if not evaluate and np.random.rand() < self.epsilon: return np.random.choice(legal_actions)
        
        state_ten = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.q_net(state_ten).squeeze(0).cpu().numpy()
            
        legal_q_values = {a: q_values[a] for a in legal_actions}
        return max(legal_q_values, key=legal_q_values.get)

    def remember(self, state, action, reward, next_state, done, next_legal):
        self._last_transition = (state, action, reward, next_state, done, next_legal)

    def train_step(self, state=None, action=None, reward=None, next_state=None, done=None, next_legal=None):
        if state is None:
            if not hasattr(self, '_last_transition') or self._last_transition is None:
                return 0.0
            state, action, reward, next_state, done, next_legal = self._last_transition
            self._last_transition = None
            
        state_ten = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        next_ten = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
        
        curr_q = self.q_net(state_ten)[0][action]
        
        if done or not next_legal:
            target_q = torch.tensor(reward, dtype=torch.float32).to(self.device)
        else:
            with torch.no_grad():
                # INVERSION DOUBLE DQN : Le Q_net choisit, le Target_net évalue
                next_q_values = self.q_net(next_ten).squeeze(0).cpu().numpy()
                best_next_a = max({a: next_q_values[a] for a in next_legal}, key=lambda x: next_q_values[x])
                target_value = self.target_net(next_ten)[0][best_next_a]
                target_q = reward + self.gamma * target_value
        
        loss = nn.MSELoss()(curr_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


class DDQNWithReplayAgent(DoubleDQNAgent):
    """Double DQN intégrant le fameux Experience Replay Buffer de DeepMind."""
    def __init__(self, state_size, action_size, lr=0.001, gamma=0.99, epsilon=1.0, epsilon_decay=0.9995, epsilon_min=0.01, batch_size=64):
        super().__init__(state_size, action_size, lr, gamma, epsilon, epsilon_decay, epsilon_min)
        self.memory = deque(maxlen=100000)
        self.batch_size = batch_size
        
    def remember(self, state, action, reward, next_state, done, next_legal):
        self.memory.append((state, action, reward, next_state, done, next_legal))
        
    def train_step(self, *args, **kwargs):
        if len(self.memory) < self.batch_size: return 0.0
        batch = random.sample(self.memory, self.batch_size)
        
        states = torch.FloatTensor(np.array([b[0] for b in batch])).to(self.device)
        actions = torch.LongTensor(np.array([b[1] for b in batch])).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(np.array([b[2] for b in batch])).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(np.array([b[3] for b in batch])).to(self.device)
        dones = torch.FloatTensor(np.array([b[4] for b in batch])).unsqueeze(1).to(self.device)
        next_legal_batch = [b[5] for b in batch]
        
        curr_q = self.q_net(states).gather(1, actions)
        
        with torch.no_grad():
            # INVERSION DOUBLE DQN (Batching)
            next_q_policy = self.q_net(next_states).cpu().numpy()
            next_q_target = self.target_net(next_states).cpu().numpy()
            max_next_q = []
            
            for i, legal_acts in enumerate(next_legal_batch):
                if not legal_acts or dones[i].item():
                    max_next_q.append(0.0)
                else:
                    best_a = max(legal_acts, key=lambda a: next_q_policy[i][a])
                    max_next_q.append(next_q_target[i][best_a])
                    
            max_next_q = torch.FloatTensor(max_next_q).unsqueeze(1).to(self.device)
            target_q = rewards + (1 - dones) * self.gamma * max_next_q
            
        loss = nn.MSELoss()(curr_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()


class PrioritizedReplayBuffer:
    """Stockage avec Probabilités échantillonnées selon l'erreur de perte (TD Error) !
    Optimisé avec un buffer circulaire (O(1) insertion)."""
    def __init__(self, capacity=100000, alpha=0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.memory = []
        self.priorities = []
        self.cursor = 0
        self.max_prio = 1.0
        
    def add(self, transition, error):
        priority = (abs(error) + 1e-5) ** self.alpha
        self.max_prio = max(self.max_prio, priority)
        
        if len(self.memory) < self.capacity:
            self.memory.append(transition)
            self.priorities.append(priority)
        else:
            self.memory[self.cursor] = transition
            self.priorities[self.cursor] = priority
            
        self.cursor = (self.cursor + 1) % self.capacity
        
    def sample(self, batch_size, beta=0.4):
        import random
        # Sampling optimisé natif C (random.choices)
        indices = random.choices(range(len(self.memory)), weights=self.priorities, k=batch_size)
        samples = [self.memory[i] for i in indices]
        
        # Calcul de l'Importance Sampling Weight (IS)
        total = len(self.memory)
        sum_prio = sum(self.priorities)
        probs_sampled = [self.priorities[i] / sum_prio for i in indices]
        weights = np.array([(total * p) ** (-beta) for p in probs_sampled])
        weights /= weights.max()
        
        return samples, indices, np.array(weights, dtype=np.float32)

    def update_priorities(self, indices, errors):
        for idx, error in zip(indices, errors):
            priority = (abs(error) + 1e-5) ** self.alpha
            self.priorities[idx] = priority
            self.max_prio = max(self.max_prio, priority)


class DDQNWithPERAgent(DDQNWithReplayAgent):
    """L'aboutissement Value-Based : Un DDQN utilisant un PER (Prioritized Experience Replay)."""
    def __init__(self, state_size, action_size, lr=0.001, gamma=0.99, epsilon=1.0, epsilon_decay=0.9995, epsilon_min=0.01, batch_size=64):
        super().__init__(state_size, action_size, lr, gamma, epsilon, epsilon_decay, epsilon_min, batch_size)
        self.memory = PrioritizedReplayBuffer(capacity=100000, alpha=0.6)
        self.beta = 0.4
        self.beta_increment = 0.0001
        
    def remember(self, state, action, reward, next_state, done, next_legal):
        # Pour une nouvelle expérience, on lui donne la priorité maximale
        # On utilise le `add` de notre buffer
        self.memory.add((state, action, reward, next_state, done, next_legal), error=self.memory.max_prio)

    def train_step(self, *args, **kwargs):
        if len(self.memory.memory) < self.batch_size: return 0.0
        
        self.beta = min(1.0, self.beta + self.beta_increment)
        batch, indices, weights = self.memory.sample(self.batch_size, beta=self.beta)
        
        states = torch.FloatTensor(np.array([b[0] for b in batch])).to(self.device)
        actions = torch.LongTensor(np.array([b[1] for b in batch])).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(np.array([b[2] for b in batch])).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(np.array([b[3] for b in batch])).to(self.device)
        dones = torch.FloatTensor(np.array([b[4] for b in batch])).unsqueeze(1).to(self.device)
        next_legal_batch = [b[5] for b in batch]
        weights_ten = torch.FloatTensor(weights).unsqueeze(1).to(self.device)
        
        curr_q = self.q_net(states).gather(1, actions)
        
        with torch.no_grad():
            next_q_policy = self.q_net(next_states).cpu().numpy()
            next_q_target = self.target_net(next_states).cpu().numpy()
            max_next_q = []
            
            for i, legal_acts in enumerate(next_legal_batch):
                if not legal_acts or dones[i].item():
                    max_next_q.append(0.0)
                else:
                    best_a = max(legal_acts, key=lambda a: next_q_policy[i][a])
                    max_next_q.append(next_q_target[i][best_a])
                    
            max_next_q = torch.FloatTensor(max_next_q).unsqueeze(1).to(self.device)
            target_q = rewards + (1 - dones) * self.gamma * max_next_q
            
        td_errors = target_q - curr_q
        self.memory.update_priorities(indices, td_errors.detach().cpu().numpy().flatten())
        
        # LOSS CORRIGÉ PAR BETA (IMPORTANCE SAMPLING)
        loss = (weights_ten * (td_errors ** 2)).mean()
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()
