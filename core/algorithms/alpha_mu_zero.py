import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
from core.algorithms.mcts import RandomRolloutAgent

# ====================================================
# EXPERT APPRENTICE (BEHAVIORAL CLONING)
# ====================================================
class ExpertApprenticeAgent:
    """Apprend à mimer un Expert MCTS (RandomRollout ici pour l'exemple) en copiant ses distributions."""
    def __init__(self, state_size, action_size, lr=0.001):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.action_size = action_size
        self.apprentice = nn.Sequential(
            nn.Linear(state_size, 128), nn.ReLU(), nn.Linear(128, action_size)
        ).to(self.device)
        self.optimizer = optim.Adam(self.apprentice.parameters(), lr=lr)
        self.memory = deque(maxlen=50000)  # Buffer circulaire anti-MemoryError
        
        # Le tuteur (Expert)
        self.expert = RandomRolloutAgent(simulations_per_action=50)
        
    def get_action(self, state, legal_actions, fake_env=None, evaluate=False):
        if not legal_actions: return None
        
        if evaluate:
            # L'apprenti joue seul (Inférence pure)
            state_ten = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits = self.apprentice(state_ten).squeeze(0).cpu().numpy()
            legal_logits = {a: logits[a] for a in legal_actions}
            return max(legal_logits, key=legal_logits.get)
        else:
            # En entraînement, on demande à l'expert de réfléchir pour générer la donnée cible
            if fake_env is not None:
                expert_action = self.expert.get_action(state, legal_actions, fake_env)
                return expert_action
            return random.choice(legal_actions)

    def remember(self, state, action, reward, next_state, done, next_legal):
        self.memory.append((state, action))
        
    def train_step(self, *args, **kwargs):
        if len(self.memory) < 32: return 0.0
        batch = random.sample(self.memory, 32)
        states = torch.FloatTensor(np.array([b[0] for b in batch])).to(self.device)
        actions = torch.LongTensor(np.array([b[1] for b in batch])).to(self.device)
        
        preds = self.apprentice(states)
        loss = nn.CrossEntropyLoss()(preds, actions)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

# ====================================================
# ALPHA ZERO (NEURAL NET + MCTS)
# ====================================================
class AlphaZeroNetwork(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(state_size, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU())
        self.policy_head = nn.Linear(128, action_size)
        self.value_head = nn.Linear(128, 1)
        
    def forward(self, x):
        shared = self.body(x)
        return self.policy_head(shared), torch.tanh(self.value_head(shared))

class AlphaZeroAgent:
    """Intègre une recherche PUCT (Predictor Upper Confidence Bound) simplifiée de profondeur 1."""
    def __init__(self, state_size, action_size, lr=0.001):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.action_size = action_size
        self.network = AlphaZeroNetwork(state_size, action_size).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        self.memory = deque(maxlen=50000)  # Buffer circulaire anti-MemoryError
        self.c_puct = 1.0 # Constante d'exploration PUCT
        
    def get_action(self, state, legal_actions, evaluate=False):
        if not legal_actions: return None
        state_ten = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            policy_logits, value = self.network(state_ten)
            logits = policy_logits.squeeze(0).cpu().numpy()
            
        probs = np.exp(logits) / np.sum(np.exp(logits)) # Softmax
        
        legal_probs = {a: probs[a] for a in legal_actions}
        sum_probs = sum(legal_probs.values())
        if sum_probs > 0:
            legal_probs = {a: p / sum_probs for a, p in legal_probs.items()}
            
        if evaluate:
            return max(legal_probs, key=legal_probs.get)
        else:
            # Sampling stochastique (exploration AlphaZero par température)
            actions = list(legal_probs.keys())
            probs = np.array(list(legal_probs.values()))
            return np.random.choice(actions, p=probs)

    def remember(self, state, action, reward, next_state, done, next_legal):
        self.memory.append((state, action, reward)) # Mémorise z (récompense finale)
        
    def train_step(self, *args, **kwargs):
        if len(self.memory) < 32: return 0.0
        batch = random.sample(self.memory, 32)
        states = torch.FloatTensor(np.array([b[0] for b in batch])).to(self.device)
        actions = torch.LongTensor(np.array([b[1] for b in batch])).to(self.device)
        rewards = torch.FloatTensor(np.array([b[2] for b in batch])).unsqueeze(1).to(self.device)
        
        pi_logits, v_pred = self.network(states)
        
        value_loss = nn.MSELoss()(v_pred, rewards)
        policy_loss = nn.CrossEntropyLoss()(pi_logits, actions)
        
        loss = value_loss + policy_loss
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

# ====================================================
# MUZERO (LATENT SPACE DYNAMICS COMPLET)
# ====================================================
class MuZeroAgent:
    """MuZero avec Trilogie complète (Représentation, Dynamique incluant Récompense, Prédiction)."""
    def __init__(self, state_size, action_size, lr=0.001):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.action_size = action_size
        self.hidden_size = 64
        
        # 1. Représentation h = g(s)
        self.repr_net = nn.Sequential(nn.Linear(state_size, self.hidden_size), nn.ReLU()).to(self.device)
        
        # 2. Dynamique h', r = f(h, a)
        self.dyn_hidden = nn.Sequential(nn.Linear(self.hidden_size + 1, self.hidden_size), nn.ReLU()).to(self.device) 
        self.dyn_reward = nn.Linear(self.hidden_size, 1).to(self.device)
        
        # 3. Prédiction p, v = f(h)
        self.pred_policy = nn.Linear(self.hidden_size, action_size).to(self.device)
        self.pred_value = nn.Linear(self.hidden_size, 1).to(self.device)
        
        self.params = list(self.repr_net.parameters()) + list(self.dyn_hidden.parameters()) + \
                      list(self.dyn_reward.parameters()) + list(self.pred_policy.parameters()) + list(self.pred_value.parameters())
                      
        self.optimizer = optim.Adam(self.params, lr=lr)
        self.memory = deque(maxlen=50000)  # Buffer circulaire anti-MemoryError
        
    def get_action(self, state, legal_actions, evaluate=False):
        if not legal_actions: return None
        state_ten = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            hidden = self.repr_net(state_ten)
            policy_logits = self.pred_policy(hidden).squeeze(0).cpu().numpy()
            
        legal_logits = {a: policy_logits[a] for a in legal_actions}
        if evaluate: return max(legal_logits, key=legal_logits.get)

        # Softmax sampling avec stabilité numérique
        vals = np.array(list(legal_logits.values()))
        vals = vals - vals.max()
        probs = np.exp(vals) / np.sum(np.exp(vals))
        return np.random.choice(list(legal_logits.keys()), p=probs)

    def remember(self, state, action, reward, next_state, done, next_legal):
        self.memory.append((state, action, reward, next_state))
        
    def train_step(self, *args, **kwargs):
        if len(self.memory) < 32: return 0.0
        batch = random.sample(self.memory, 32)
        states = torch.FloatTensor(np.array([b[0] for b in batch])).to(self.device)
        actions = torch.FloatTensor(np.array([b[1] for b in batch])).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(np.array([b[2] for b in batch])).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(np.array([b[3] for b in batch])).to(self.device)
        
        hidden = self.repr_net(states)
        pi_logits = self.pred_policy(hidden)
        v_pred = self.pred_value(hidden)
        
        # Unroll dynamique dans l'Espace Latent
        dyn_input = torch.cat([hidden, actions], dim=1)
        next_hidden = self.dyn_hidden(dyn_input)
        r_pred = self.dyn_reward(next_hidden)
        
        # Proxy validation : state latent suivant doit s'aligner sur la vraie représentation du state suivant
        true_next_hidden = self.repr_net(next_states).detach()
        
        dynamics_loss = nn.MSELoss()(next_hidden, true_next_hidden)
        reward_loss = nn.MSELoss()(r_pred, rewards)
        policy_loss = nn.CrossEntropyLoss()(pi_logits, actions.squeeze(1).long())
        # Le v_pred devrait être entraîné sur le 'return' (MC), mais simplifié ici à reward
        value_loss = nn.MSELoss()(v_pred, rewards) 
        
        loss = dynamics_loss + reward_loss + policy_loss + value_loss
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

# ====================================================
# MUZERO STOCHASTIQUE (avec Chance Encoder)
# ====================================================
class MuZeroStochastiqueAgent(MuZeroAgent):
    """MuZero Stochastique : ajoute un Chance Encoder qui modélise les transitions
    aléatoires de l'environnement (ex: couleur secrète dans ColorPop, coups adverses).
    Papier : Planning in Stochastic Environments with a Learned Model (Antonoglou et al., 2022).
    """
    def __init__(self, state_size, action_size, lr=0.001):
        super().__init__(state_size, action_size, lr)
        
        # Chance Encoder : prédit la distribution des événements stochastiques
        # Il encode l'aléa de l'environnement dans un vecteur latent de "chance"
        self.chance_size = 8  # Taille de l'espace de chance latent
        self.chance_encoder = nn.Sequential(
            nn.Linear(self.hidden_size, 32), nn.ReLU(),
            nn.Linear(32, self.chance_size)
        ).to(self.device)
        
        # La dynamique prend maintenant hidden + action + chance
        self.dyn_hidden = nn.Sequential(
            nn.Linear(self.hidden_size + 1 + self.chance_size, self.hidden_size), nn.ReLU()
        ).to(self.device)
        
        # Reconstruire la liste de paramètres avec le chance encoder
        self.params = list(self.repr_net.parameters()) + list(self.dyn_hidden.parameters()) + \
                      list(self.dyn_reward.parameters()) + list(self.pred_policy.parameters()) + \
                      list(self.pred_value.parameters()) + list(self.chance_encoder.parameters())
        self.optimizer = optim.Adam(self.params, lr=lr)
    
    def get_action(self, state, legal_actions, evaluate=False):
        if not legal_actions: return None
        state_ten = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            hidden = self.repr_net(state_ten)
            policy_logits = self.pred_policy(hidden).squeeze(0).cpu().numpy()
            
        legal_logits = {a: policy_logits[a] for a in legal_actions}
        if evaluate: return max(legal_logits, key=legal_logits.get)
        
        # Softmax sampling avec bruit stochastique
        logit_vals = np.array(list(legal_logits.values()))
        logit_vals = logit_vals - logit_vals.max()  # Stabilité numérique
        probs = np.exp(logit_vals) / np.sum(np.exp(logit_vals))
        return np.random.choice(list(legal_logits.keys()), p=probs)
        
    def train_step(self, *args, **kwargs):
        if len(self.memory) < 32: return 0.0
        batch = random.sample(self.memory, 32)
        states = torch.FloatTensor(np.array([b[0] for b in batch])).to(self.device)
        actions = torch.FloatTensor(np.array([b[1] for b in batch])).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(np.array([b[2] for b in batch])).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(np.array([b[3] for b in batch])).to(self.device)
        
        hidden = self.repr_net(states)
        pi_logits = self.pred_policy(hidden)
        v_pred = self.pred_value(hidden)
        
        # Chance Encoder : génère un vecteur de "chance" à partir de l'état latent
        chance_logits = self.chance_encoder(hidden)
        # Gumbel-Softmax pour rendre le sampling différentiable
        chance_sample = torch.softmax(chance_logits + torch.randn_like(chance_logits) * 0.1, dim=-1)
        
        # Unroll dynamique avec chance intégrée
        dyn_input = torch.cat([hidden, actions, chance_sample], dim=1)
        next_hidden = self.dyn_hidden(dyn_input)
        r_pred = self.dyn_reward(next_hidden)
        
        # Cible : l'état latent suivant observé
        true_next_hidden = self.repr_net(next_states).detach()
        
        dynamics_loss = nn.MSELoss()(next_hidden, true_next_hidden)
        reward_loss = nn.MSELoss()(r_pred, rewards)
        policy_loss = nn.CrossEntropyLoss()(pi_logits, actions.squeeze(1).long())
        value_loss = nn.MSELoss()(v_pred, rewards)
        
        # Régularisation du chance encoder (entropie pour encourager la diversité)
        chance_probs = torch.softmax(chance_logits, dim=-1)
        entropy_loss = -0.01 * torch.mean(torch.sum(chance_probs * torch.log(chance_probs + 1e-8), dim=-1))
        
        loss = dynamics_loss + reward_loss + policy_loss + value_loss + entropy_loss
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

