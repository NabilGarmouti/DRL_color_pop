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


class ReinforceAgent:
    """Vanilla REINFORCE (Monte Carlo Policy Gradient)."""
    def __init__(self, state_size, action_size, lr=0.001, gamma=0.99):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.action_size = action_size
        self.gamma = gamma
        self.policy = PolicyNetwork(state_size, action_size).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        
        # On-Policy storage
        self.saved_log_probs = []
        self.rewards = []

    def get_action(self, state, legal_actions, evaluate=False):
        if not legal_actions: return None
        state_ten = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        logits = self.policy(state_ten).squeeze(0)
        
        # Action Masking : Probabilité NULLE sur les coups illégaux
        masked = torch.full((self.action_size,), -1e9, device=self.device)
        masked[legal_actions] = logits[legal_actions]
        
        probs = torch.softmax(masked, dim=-1)
        m = Categorical(probs)
        action = m.sample()
        
        # Le coeur du REINFORCE : on capture le log de la probabilité choisie pour modifier les poids futurs.
        self.saved_log_probs.append(m.log_prob(action))
        return action.item()

    def train_step(self):
        """Mise à jour en FIND D'ÉPISODE UNIQUEMENT (Monte Carlo pur)."""
        if not self.saved_log_probs: return
        
        R = 0
        returns = []
        for r in self.rewards[::-1]:
            R = r + self.gamma * R
            returns.insert(0, R)
            
        returns = torch.tensor(returns).to(self.device)
        
        # Objective Function: Somme(log_prob * Return) à MAXIMISER (donc MSE à minimiser en négatif)
        policy_loss = []
        for log_prob, R in zip(self.saved_log_probs, returns):
            policy_loss.append(-log_prob * R)
            
        policy_loss = torch.stack(policy_loss).sum()
        
        self.optimizer.zero_grad()
        policy_loss.backward()
        self.optimizer.step()
        
        self.saved_log_probs.clear()
        self.rewards.clear()


class ReinforceBaselineAgent(ReinforceAgent):
    """Amélioration classique de REINFORCE : Soustraction de la moyenne."""
    def train_step(self):
        if not self.saved_log_probs: return
        R = 0
        returns = []
        for r in self.rewards[::-1]:
            R = r + self.gamma * R
            returns.insert(0, R)
            
        returns = torch.tensor(returns).to(self.device)
        
        # INNOVATION BASELINE : Soustraction de la Moyenne pour baisser la haute Variance de REINFORCE
        returns = (returns - returns.mean()) / (returns.std() + 1e-9)
        
        policy_loss = []
        for log_prob, R in zip(self.saved_log_probs, returns):
            policy_loss.append(-log_prob * R)
            
        policy_loss = torch.stack(policy_loss).sum()
        self.optimizer.zero_grad()
        policy_loss.backward()
        self.optimizer.step()
        
        self.saved_log_probs.clear()
        self.rewards.clear()


class ActorCriticAgent:
    """REINFORCE Baseline Learned by a Critic (Structure A2C simple).
    Un Réseau décide quoi jouer (Actor), l'autre juge si c'est bien (Critic)."""
    # L'architecture Pytorch est déjà présente et complétée dans le PPO (core/algorithms/ppo.py).
    # Le principe reste identique sans les coupures (clipping ratio) du PPO.
    pass
