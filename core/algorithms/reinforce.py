import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

class PolicyNetwork(nn.Module):
    """Réseau de Neurones dédié unilatéralement au Policy Gradient (REINFORCE)."""
    def __init__(self, state_size, action_size):
        super(PolicyNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size, 128)
        self.fc2 = nn.Linear(128, 128)
        self.out = nn.Linear(128, action_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.out(x)


class ActorCriticNetwork(nn.Module):
    """Réseau à deux têtes pour le Baseline appris par un Critic."""
    def __init__(self, state_size, action_size):
        super(ActorCriticNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size, 128)
        self.fc2 = nn.Linear(128, 128)
        self.actor_head = nn.Linear(128, action_size)
        self.critic_head = nn.Linear(128, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        policy_logits = self.actor_head(x)
        value = self.critic_head(x)
        return policy_logits, value


class ReinforceAgent:
    """Vanilla REINFORCE (Monte Carlo Policy Gradient)."""
    def __init__(self, state_size, action_size, lr=0.0001, gamma=0.99): # LR baissé selon Amir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.action_size = action_size
        self.gamma = gamma
        self.policy = PolicyNetwork(state_size, action_size).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        
        self.saved_log_probs = []
        self.rewards = []

    def get_action(self, state, legal_actions, evaluate=False):
        if not legal_actions: return None
        state_ten = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        logits = self.policy(state_ten).squeeze(0)
        
        masked = torch.full((self.action_size,), -1e9, device=self.device)
        masked[legal_actions] = logits[legal_actions]
        
        probs = torch.softmax(masked, dim=-1)
        if evaluate:
            return torch.argmax(probs).item()
        
        m = Categorical(probs)
        action = m.sample()
        self.saved_log_probs.append(m.log_prob(action))
        return action.item()

    def remember(self, state, action, reward, next_state, done, next_legal):
        self.rewards.append(reward)

    def train_step(self, *args, **kwargs):
        # Entraînement en fin d'épisode pour Monte Carlo
        pass

    def on_episode_end(self):
        if not self.saved_log_probs: return 0.0
        R = 0
        returns = []
        for r in self.rewards[::-1]:
            R = r + self.gamma * R
            returns.insert(0, R)
            
        returns = torch.tensor(returns).to(self.device)
        
        policy_loss = []
        for log_prob, R in zip(self.saved_log_probs, returns):
            policy_loss.append(-log_prob * R)
            
        loss = torch.stack(policy_loss).sum()
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        self.saved_log_probs.clear()
        self.rewards.clear()
        return loss.item()


class ReinforceBaselineAgent(ReinforceAgent):
    """Amélioration classique de REINFORCE : Soustraction de la moyenne."""
    def on_episode_end(self):
        if not self.saved_log_probs: return 0.0
        R = 0
        returns = []
        for r in self.rewards[::-1]:
            R = r + self.gamma * R
            returns.insert(0, R)
            
        returns = torch.tensor(returns).to(self.device)
        returns = (returns - returns.mean()) / (returns.std() + 1e-9) # INNOVATION BASELINE
        
        policy_loss = []
        for log_prob, R in zip(self.saved_log_probs, returns):
            policy_loss.append(-log_prob * R)
            
        loss = torch.stack(policy_loss).sum()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        self.saved_log_probs.clear()
        self.rewards.clear()
        return loss.item()


class ActorCriticAgent:
    """REINFORCE Baseline Learned by a Critic (Structure A2C)."""
    def __init__(self, state_size, action_size, lr=0.0001, gamma=0.99):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.action_size = action_size
        self.gamma = gamma
        self.network = ActorCriticNetwork(state_size, action_size).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        
        self.saved_log_probs = []
        self.values = []
        self.rewards = []

    def get_action(self, state, legal_actions, evaluate=False):
        if not legal_actions: return None
        state_ten = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        logits, value = self.network(state_ten)
        logits = logits.squeeze(0)
        
        masked = torch.full((self.action_size,), -1e9, device=self.device)
        masked[legal_actions] = logits[legal_actions]
        
        probs = torch.softmax(masked, dim=-1)
        if evaluate: return torch.argmax(probs).item()
        
        m = Categorical(probs)
        action = m.sample()
        
        self.saved_log_probs.append(m.log_prob(action))
        self.values.append(value.squeeze(0))
        return action.item()

    def remember(self, state, action, reward, next_state, done, next_legal):
        self.rewards.append(reward)

    def train_step(self, *args, **kwargs):
        pass

    def on_episode_end(self):
        if not self.saved_log_probs: return 0.0
        R = 0
        returns = []
        for r in self.rewards[::-1]:
            R = r + self.gamma * R
            returns.insert(0, R)
            
        returns = torch.tensor(returns).to(self.device)
        values = torch.stack(self.values).squeeze(-1)

        # Calcul de l'avantage (Actor) et de l'erreur du Critic
        advantages = returns - values.detach()
        
        policy_loss = []
        for log_prob, advantage in zip(self.saved_log_probs, advantages):
            policy_loss.append(-log_prob * advantage)
        policy_loss = torch.stack(policy_loss).sum()
        
        value_loss = nn.MSELoss()(values, returns)
        
        loss = policy_loss + value_loss
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        self.saved_log_probs.clear()
        self.values.clear()
        self.rewards.clear()
        return loss.item()
