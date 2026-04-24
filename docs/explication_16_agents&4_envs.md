# Mapping et Explication des 16 Agents du Syllabus

Ce document a pour but de vous repérer dans le code source de notre projet. 

En Programmation Orientée Objet (POO), nous ne créons pas "un fichier par algorithme". Les algorithmes d'une même famille partagent des fonctions communes (comme les architectures neuronales de base). Nous les avons donc regroupés sous forme de **Classes** (agents) à l'intérieur de **7 fichiers Python** (`core/algorithms/*.py`).

Voici le mapping exact pour prouver que **100% des 16 agents demandés** par le professeur sont codés :

---

### Famille 1 : Les Heuristiques & Non-Entraînés
*Ces algorithmes ne possèdent pas de réseaux de neurones, ils calculent ou jouent de manière brute.*

1. **Random** ➔ Implémenté dans `simulate_random.py` et `core/player.py`. 
   - **Ce qu'il fait :** Joue un coup de manière complètement aléatoire parmi les coups légaux.
2. **RandomRollout** ➔ Implémenté dans `core/algorithms/mcts.py` (Classe `RandomRolloutAgent`). 
   - **Ce qu'il fait :** Avant de jouer, il simule plusieurs parties virtuelles aléatoires jusqu'à la fin pour chaque coup légal. Il choisit le coup qui a rapporté le plus de victoires.
3. **Monte Carlo Tree Search (UCT)** ➔ Implémenté dans `core/algorithms/mcts.py` (Classe `MCTSAgent`). 
   - **Ce qu'il fait :** Construit un arbre mathématique intelligent. Il équilibre l'exploration (découvrir de nouvelles branches) et l'exploitation (creuser les branches gagnantes) via la formule mathématique UCB1.

---

### Famille 2 : Les Value-Based (Fichiers `q_learning.py`, `dqn.py`, `advanced_dqn.py`)
*Ces algorithmes essaient d'estimer la "Valeur" absolue d'un état du plateau.*

4. **TabularQLearning** ➔ Implémenté dans `core/algorithms/q_learning.py` (Classe `QLearningAgent`). 
   - **Ce qu'il fait :** Utilise un immense tableau (Dictionnaire) pour stocker les scores de chaque état. Il met à jour les scores à chaque partie.
5. **DeepQLearning (DQN)** ➔ Implémenté dans `core/algorithms/dqn.py` (Classe `DQNAgent`). 
   - **Ce qu'il fait :** Remplace le tableau du Q-Learning par un Réseau de Neurones, ce qui lui permet de deviner la valeur de situations qu'il n'a encore jamais vues.
6. **DoubleDeepQLearning** ➔ Implémenté dans `core/algorithms/advanced_dqn.py` (Classe `DoubleDQNAgent`). 
   - **Ce qu'il fait :** Sépare le réseau en deux (Network et TargetNetwork). Cela empêche l'IA d'être trop optimiste et de surestimer ses récompenses.
7. **DoubleDeepQLearningWithExperienceReplay** ➔ Implémenté dans `core/algorithms/advanced_dqn.py` (Classe `DDQNWithReplayAgent`). 
   - **Ce qu'il fait :** Ajoute une "Mémoire" (Replay Buffer). L'agent pioche au hasard dans ses souvenirs passés pour s'entraîner, ce qui lui évite d'oublier comment jouer.
8. **DoubleDeepQLearningWithPrioritizedExperienceReplay** ➔ Implémenté dans `core/algorithms/advanced_dqn.py` (Classe `DDQNWithPERAgent`). 
   - **Ce qu'il fait :** Ajoute des "priorités" à la mémoire. Les souvenirs où l'I.A s'est trompée ont une priorité plus forte pour être rejoués plus souvent (intègre la pondération d'Importance Sampling).

---

### Famille 3 : Les Policy-Based (Fichiers `reinforce.py`, `ppo.py`)
*Ces algorithmes apprennent directement la probabilité de jouer chaque coup (la Stratégie) sans estimer la valeur du plateau.*

9. **REINFORCE** ➔ Implémenté dans `core/algorithms/reinforce.py` (Classe `ReinforceAgent`). 
   - **Ce qu'il fait :** Joue toute une partie avec son réseau. À la fin, s'il a gagné, il augmente la probabilité de tous les coups qu'il a joué. S'il a perdu, il la baisse.
10. **REINFORCE with mean baseline** ➔ Implémenté dans `core/algorithms/reinforce.py` (Classe `ReinforceBaselineAgent`). 
    - **Ce qu'il fait :** Améliore REINFORCE en soustrayant la moyenne des récompenses. Cela stabilise mathématiquement l'apprentissage (réduction de la variance).
11. **REINFORCE with Baseline Learned by a Critic** ➔ Implémenté dans `core/algorithms/reinforce.py` (Classe `ActorCriticAgent`). 
    - **Ce qu'il fait :** Utilise DEUX réseaux. L'"Acteur" choisit les coups, et le "Critique" donne une note à chaque coup de l'acteur en direct.
12. **PPO A2C style** ➔ Implémenté dans `core/algorithms/ppo.py` (Classe `PPOAgent`). 
    - **Ce qu'il fait :** C'est l'algorithme le plus utilisé par l'industrie aujourd'hui (ChatGPT). Il utilise la règle du "Clipping" pour s'assurer que la stratégie ne change jamais trop brusquement, ce qui le rend ultra stable.

---

### Famille 4 : Les Avancés GAFAM / DeepMind (Fichier `alpha_mu_zero.py`)
*Les algorithmes ultimes qui mélangent Réseaux de Neurones et Arbre de simulation.*

13. **Expert Apprentice** ➔ Implémenté dans `core/algorithms/alpha_mu_zero.py` (Classe `ExpertApprenticeAgent`). 
    - **Ce qu'il fait :** On fait jouer le MCTS (l'expert), et le réseau de neurones de l'Apprenti essaie d'imiter ses choix via clonage de comportement.
14. **Alpha Zero** ➔ Implémenté dans `core/algorithms/alpha_mu_zero.py` (Classe `AlphaZeroAgent`). 
    - **Ce qu'il fait :** Remplace les simulations aléatoires du MCTS par son propre réseau de neurones (Value et Policy). Il planifie intelligemment en coupant les branches improbables.
15. **MuZero** ➔ Implémenté dans `core/algorithms/alpha_mu_zero.py` (Classe `MuZeroAgent`). 
    - **Ce qu'il fait :** L'algorithme le plus complexe du lot. Contrairement à AlphaZero, MuZero n'a même pas accès aux règles du jeu ! Il utilise 3 réseaux (Représentation, Dynamique, Prédiction) pour simuler le jeu dans un "Espace Latent" abstrait qu'il invente lui-même.
16. **MuZero stochastique** ➔ Implémenté dans `core/algorithms/alpha_mu_zero.py` (Classe `MuZeroStochastiqueAgent`). 
    - **Ce qu'il fait :** Une extension de MuZero capable de gérer l'aléatoire et la chance (Environnements Stochastiques) lors de sa modélisation de la dynamique du jeu.

---

## 🌍 Les Environnements d'Entraînement (Jeux)

Pour faire évoluer nos I.A. progressivement, nous avons créé 4 environnements "from-scratch" (dans le dossier `core/envs/`) sans utiliser Gymnasium.

1. **Line World** ➔ Fichier `core/envs/line_world.py`
   - **Le but :** L'agent est sur une ligne 1D. Il doit aller tout à droite pour gagner, sans tomber à gauche.
   - **Utilité :** C'est le "Hello World" du Reinforcement Learning. Il sert à prouver que nos algorithmes les plus basiques (Q-Learning) arrivent à apprendre.
2. **Grid World** ➔ Fichier `core/envs/grid_world.py`
   - **Le but :** Un labyrinthe 2D (grille). L'agent doit trouver la sortie en évitant les pièges.
   - **Utilité :** Valider que l'IA arrive à apprendre la navigation spatiale simple.
3. **Tic-Tac-Toe (Morpion)** ➔ Fichier `core/envs/tic_tac_toe.py`
   - **Le but :** Le jeu classique du Morpion en 3x3.
   - **Utilité :** C'est le premier jeu **Multi-Joueurs à somme nulle**. Il permet de tester les arbres heuristiques (MCTS) et la logique du "Self-Play" de base.
4. **ColorPop** ➔ Fichier `core/envs/colorpop.py`
   - **Le but :** Le défi Ultime du projet. Un jeu de blocs de couleurs type "Candy Crush" en 10x10 avec gravité et système de "Couleurs Secrètes" (chaque joueur marque des points uniquement en cassant sa propre couleur cachée).
   - **Utilité :** L'espace combinatoire est gigantesque. Seuls les réseaux de neurones profonds (DQN) ou les algorithmes GAFAM (AlphaZero, MuZero) ont une chance de maîtriser ce jeu grâce à leur architecture avancée.
