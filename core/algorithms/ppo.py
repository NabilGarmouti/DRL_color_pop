import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

class PPOActorCritic(nn.Module):
    def __init__(self, state_size, action_size):
        super(PPOActorCritic, self).__init__()
        self.fc1 = nn.Linear(state_size, 128)
        self.fc2 = nn.Linear(128, 128)
        self.actor_out = nn.Linear(128, action_size)
        self.critic_out = nn.Linear(128, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.actor_out(x), self.critic_out(x)

class PPOAgent:
    """Agent Proximal Policy Optimization From-Scratch (Actor-Critic)."""
    def __init__(self, state_size, action_size, lr=3e-4, gamma=0.99, clip_epsilon=0.2, k_epochs=10, update_every=512):
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.clip_epsilon = clip_epsilon
        self.k_epochs = k_epochs
        self.update_timestep = update_every
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.network = PPOActorCritic(state_size, action_size).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        
        self.memory = []
        self.timestep_counter = 0

    def get_action(self, state, legal_actions, evaluate=False):
        if not legal_actions: return None
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits, value = self.network(state_tensor)
            logits = logits.squeeze(0).cpu()
            value = value.squeeze(0).cpu().item()

        masked_logits = torch.full((self.action_size,), -1e9)
        masked_logits[legal_actions] = logits[legal_actions]
        probs = torch.softmax(masked_logits, dim=-1)
        
        if evaluate:
            return torch.argmax(probs).item()
            
        m = Categorical(probs)
        action = m.sample().item()
        
        self.last_log_prob = m.log_prob(torch.tensor(action)).item()
        self.last_value = value
        self.last_legal_actions = legal_actions # Nécessaire pour recréer le masque
        return action

    def remember(self, state, action, reward, next_state, done, next_legal):
        self.memory.append((
            state, action, self.last_log_prob, reward, self.last_value, done, self.last_legal_actions
        ))

    def train_step(self):
        """PPO Update est déclenché par lots (policy updates)."""
        self.timestep_counter += 1
        if self.timestep_counter % self.update_timestep != 0 or len(self.memory) == 0:
            return 0.0

        states, actions, old_logprobs, rewards, values, dones, legals = zip(*self.memory)
        
        # Calcul des Monte Carlo Returns
        discounted_returns = []
        R = 0
        for reward, done in zip(reversed(rewards), reversed(dones)):
            if done: R = 0
            R = reward + (self.gamma * R)
            discounted_returns.insert(0, R)
            
        returns = torch.FloatTensor(discounted_returns).to(self.device)
        returns = (returns - returns.mean()) / (returns.std() + 1e-7)

        old_states = torch.FloatTensor(np.array(states)).to(self.device)
        old_actions = torch.LongTensor(actions).to(self.device)
        old_logprobs = torch.FloatTensor(old_logprobs).to(self.device)
        old_values = torch.FloatTensor(values).to(self.device)

        advantages = returns - old_values.detach()
        avg_loss = 0

        # Optimisation k_epochs fois sur le même batch de mémoire (avantage du PPO)
        for _ in range(self.k_epochs):
            logits, new_values = self.network(old_states)
            logits = logits.squeeze(-1)
            new_values = new_values.squeeze(-1)

            # Retailler et re-évaluer les log_probs en fonction de la nouvelle politique
            new_logprobs = []
            entropy = 0
            for i in range(len(legals)):
                masked_logits = torch.full((self.action_size,), -1e9, device=self.device)
                masked_logits[legals[i]] = logits[i][legals[i]]
                probs = torch.softmax(masked_logits, dim=-1)
                m = Categorical(probs)
                new_logprobs.append(m.log_prob(old_actions[i]))
                entropy += m.entropy()
                
            new_logprobs = torch.stack(new_logprobs)
            entropy = entropy / len(legals)

            # Ratio de proba (Nouvelle Politique / Ancienne)
            ratios = torch.exp(new_logprobs - old_logprobs)

            # Clipped Surrogate Objective
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
            actor_loss = -torch.min(surr1, surr2).mean()

            critic_loss = nn.MSELoss()(new_values, returns)
            
            loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            avg_loss += loss.item()

        self.memory.clear()
        return avg_loss / self.k_epochs

    def decay_epsilon(self):
        pass # PPO explore par l'Entropy et l'échantillonnage de sa distribution
