import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque

class DQNNetwork(nn.Module):
    """
    Réseau Dense Simple (Multi-Layer Perceptron) pour estimer la Q-Value.
    """
    def __init__(self, state_size, action_size):
        super(DQNNetwork, self).__init__()
        # Architecture profonde de bas niveau adaptée aux "Features Vectors" 1D de ColorPop
        self.fc1 = nn.Linear(state_size, 128)
        self.fc2 = nn.Linear(128, 128)
        self.out = nn.Linear(128, action_size)
        
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.out(x)

class DQNAgent:
    """Agent Neuronal Deep Q-Network implémenté from-scratch."""
    def __init__(self, state_size, action_size, lr=0.001, gamma=0.99, epsilon=1.0, epsilon_decay=0.9995, epsilon_min=0.01, batch_size=64):
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.batch_size = batch_size
        
        # Support Puce GPU Apple M1/M2/M3 et Nvidia
        if torch.cuda.is_available(): self.device = torch.device("cuda")
        elif torch.backends.mps.is_available(): self.device = torch.device("mps")
        else: self.device = torch.device("cpu")
        
        self.q_network = DQNNetwork(state_size, action_size).to(self.device)
        self.target_network = DQNNetwork(state_size, action_size).to(self.device)
        self.update_target_network()
        
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.memory = deque(maxlen=100000) # [UPDATE AMIR] Memory Replay Buffer Massif
        
    def update_target_network(self):
        """Bloque périodiquement le réseau Target pour stabiliser l'apprentissage."""
        self.target_network.load_state_dict(self.q_network.state_dict())
        
    def get_action(self, state, legal_actions, evaluate=False):
        if not legal_actions:
            return None
            
        if not evaluate and np.random.rand() < self.epsilon:
            return np.random.choice(legal_actions)
            
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            # Inférence Neurone
            q_values = self.q_network(state_tensor).squeeze(0).cpu().numpy()
            
        # Application brutale du "Legal Action Masking" du Moteur Maison
        legal_q_values = {a: q_values[a] for a in legal_actions}
        best_a = max(legal_q_values, key=legal_q_values.get)
        return best_a
        
    def remember(self, state, action, reward, next_state, done, next_legal_actions):
        self.memory.append((state, action, reward, next_state, done, next_legal_actions))
        
    def train_step(self):
        """Backpropagation du Batch issu de la mémoire (Experience Replay)."""
        if len(self.memory) < self.batch_size:
            return 0.0 
            
        batch = random.sample(self.memory, self.batch_size)
        
        # Batching Tensoriel Rapide
        states = torch.FloatTensor(np.array([b[0] for b in batch])).to(self.device)
        actions = torch.LongTensor(np.array([b[1] for b in batch])).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(np.array([b[2] for b in batch])).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(np.array([b[3] for b in batch])).to(self.device)
        dones = torch.FloatTensor(np.array([b[4] for b in batch])).unsqueeze(1).to(self.device)
        next_legal_actions_batch = [b[5] for b in batch]
        
        # État courant estimé Q(S,A)
        curr_q = self.q_network(states).gather(1, actions)
        
        # Max R + Q(S', A') sur le Target Network
        with torch.no_grad():
            next_q_all = self.target_network(next_states).cpu().numpy()
            max_next_q = []
            for i, legal_acts in enumerate(next_legal_actions_batch):
                if not legal_acts or dones[i].item():
                    max_next_q.append(0.0)
                else:
                    max_next_q.append(max([next_q_all[i][a] for a in legal_acts]))
            max_next_q = torch.FloatTensor(max_next_q).unsqueeze(1).to(self.device)
            target_q = rewards + (1 - dones) * self.gamma * max_next_q
            
        loss = nn.MSELoss()(curr_q, target_q)
        
        self.optimizer.zero_grad()
        loss.backward() # Calcul des Gradients
        self.optimizer.step() # Descente de Gradient
        
        return loss.item()
        
    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
