import numpy as np
import copy
import math

class RandomRolloutAgent:
    """Heuristique : Pour chaque Action Légale, on clone l'environnement virtuel et on joue de façon 
    totalement aléatoire (Rollout) jusqu'à la fin. L'action avec la plus grosse récompense espérée est choisie."""
    def __init__(self, simulations_per_action=100):
        self.simulations_per_action = simulations_per_action

    def get_action(self, state, legal_actions, fake_env_clone):
        if not legal_actions: return None
        
        best_action = None
        best_score = -float('inf')
        
        for action in legal_actions:
            total_score = 0
            for _ in range(self.simulations_per_action):
                env = copy.deepcopy(fake_env_clone)
                _, reward, done, _ = env.step(action)
                score = reward
                
                # Rollout pur (Jouer aléatoirement jusqu'au bout de la matrice temporelle)
                sim_steps = 0
                while not done and sim_steps < 50: # Sécurité Anti-Boucle infinie
                    sim_legals = env.get_available_actions()
                    if not sim_legals: break
                    random_act = np.random.choice(sim_legals)
                    _, r, done, _ = env.step(random_act)
                    score += r
                    sim_steps += 1
                    
                total_score += score
                
            avg_score = total_score / self.simulations_per_action
            if avg_score > best_score:
                best_score = avg_score
                best_action = action
                
        return best_action


class MCTSNode:
    """Un Node vital pour mémoriser l'arbre des possibles du jeu (Morpion/ColorPop)."""
    def __init__(self, state_str, parent=None, action_taken=None):
        self.state_str = state_str
        self.parent = parent
        self.action_taken = action_taken # Comment on est arrivé ici
        self.children = []
        self.visits = 0
        self.value_sum = 0
        self.untried_actions = [] # Rempli à l'expansion
        
    def ucb1(self, c_param=math.sqrt(2)):
        if self.visits == 0: return float('inf')
        # Formule de l'Upper Confidence Bound (Exploitation + C * sqrt(ln(N)/n))
        exploitation = self.value_sum / self.visits
        exploration = c_param * math.sqrt(math.log(self.parent.visits) / self.visits)
        return exploitation + exploration

class MCTSAgent:
    """Monte Carlo Tree Search (UCT). La puissance pure de la recherche empirique, aïeule d'AlphaGo."""
    def __init__(self, num_simulations=1000):
        self.num_simulations = num_simulations

    def get_action(self, state, legal_actions, base_env):
        if not legal_actions: return None
        
        root = MCTSNode(str(state))
        root.untried_actions = legal_actions.copy()
        
        for _ in range(self.num_simulations):
            node = root
            env = copy.deepcopy(base_env)
            
            # 1. SELECTION (On descend dans l'Arbre via UCB1)
            while not node.untried_actions and node.children:
                node = max(node.children, key=lambda c: c.ucb1())
                env.step(node.action_taken)
                
            # 2. EXPANSION (On déplie une nouvelle feuille)
            if node.untried_actions:
                action = np.random.choice(node.untried_actions)
                node.untried_actions.remove(action)
                obs, _, _, _ = env.step(action)
                
                child_node = MCTSNode(str(env.encode_state()), parent=node, action_taken=action)
                child_node.untried_actions = env.get_available_actions()
                node.children.append(child_node)
                node = child_node
                
            # 3. SIMULATION (Le fameux Rollout Aléatoire)
            temp_done = env.is_game_over()
            sim_reward = 0
            sim_steps = 0
            while not temp_done and sim_steps < 50: # Sécurité Anti-Boucle infinie
                acts = env.get_available_actions()
                if not acts: break
                a = np.random.choice(acts)
                _, r, temp_done, _ = env.step(a)
                sim_reward += r
                sim_steps += 1
                
            # 4. BACKPROPAGATION (Remontée de la valeur MCTS le long des branches parents)
            while node is not None:
                node.visits += 1
                node.value_sum += sim_reward
                node = node.parent
                
        # Le coup choisi est l'enfant du Node racine le plus ROBUSTE (Le plus visité, pas forcément the best score)
        best_child = max(root.children, key=lambda c: c.visits)
        return best_child.action_taken
