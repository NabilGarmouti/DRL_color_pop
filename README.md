# 🔴🔵 Connect Four DRL - Deep Reinforcement Learning

> Projet académique de création d'un environnement "Puissance 4" compatible OpenAI Gymnasium, et d'entraînement d'agents avec Stable-Baselines3 (PPO & DQN).

## 1. ⚙️ Installation Rapide

Pour tester et évaluer ce projet, clonez le dépôt et installez les dépendances dans un environnement virtuel Python.

```bash
# 1. Créer et activer l'environnement virtuel (Windows)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Installer les dépendances RL (PyTorch & Stable-Baselines3)
pip install -r requirements.txt
```

## 2. 🎮 Démonstration (Jouer contre l'IA ou simuler)

Vous pouvez lancer la démo manuelle pour vous confronter au moteur, ou simuler la vitesse brute du jeu.

```bash
# Lancer la simulation temporelle massive (Numpy brut)
python simulate_random.py

# Jouer soi-même (Rouge) contre le Bot Aléatoire (Jaune) via Pygame
python play_human.py
```

## 3. 🧠 Reproduction des Expériences (Entraînement des Algorithmes)

Le projet compare l'apprentissage de **PPO** (Proximal Policy Optimization) et **DQN** (Deep Q-Network). Le *Reward Shaping* éducatif a été intégré à l'environnement pour apprendre aux neurones la gravité (ne pas jouer dans les colonnes pleines, récompense massivement négative).

### A. Lancer les Apprentissages
Pour regénérer les modèles "cerveaux" (`.zip`) depuis zéro (comptez environ 1 à 2 minutes par fichier sur un GPU/CPU moderne) :

```bash
python train.py     # Entraîne le modèle PPO
python train_dqn.py # Entraîne le modèle DQN
```

### B. Obtenir les Graphiques Académiques
Une fois les scripts de *train* terminés, lancez le serveur analytique local pour extraire les courbes de Reward, d'entropie et de Loss (très utile pour les rapports de soutenance) :

```bash
tensorboard --logdir ./tensorboard_logs/
# Ouvrez ensuite un navigateur et allez sur http://localhost:6006
```

## 4. ⚔️ Mode Arena : Tableau de Bord des Métriques

Une fois les agents PPO et DQN entraînés, lancez le fichier `evaluate.py`. Le code se transforme en véritable Arène DRL. L'Arène oppose formellement l'Agent Random, PPO et DQN sur 1000 parties croisées pour extraire les Winrates finaux :

```bash
python evaluate.py
```

> Note sur les résultats : La variable "Erreurs" indique si le modèle a été confronté au phénomène *Out-Of-Distribution*, le poussant à tenter de jouer un coup illégal face à un chaos algorithmique adverse qu'il n'avait jamais rencontré durant son entraînement (Distribution Shift).

## Architecture du Code source

Le code est structuré selon les standards stricts MLOps/RL de la Separation of Concerns :
- `core/` : Héberge l'astucieuse logique mathématique tensorielle (`game_logic.py`), le Wrapper d'Environnement Gymnasium (`environment.py`) gérant l'Inversion Canonique de Plateau, et les fondations `player.py`.
- `ui/` : L'IHM totalement découplée des données métiers via `simple_gui.py` (Pygame).
- `docs/` : Les spécifications théoriques de modélisation du MDP et de la reward function.
- `tests/` : Suite complète de tests unitaires `pytest` pour certifier l'absence de régression du moteur physique.
