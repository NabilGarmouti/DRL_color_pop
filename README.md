# 🟦🟩 ColorPop DRL - Projet Machine Learning

Ce projet universitaire implémente l'environnement formel complet du jeu de réflexion solo "ColorPop" (variante algorithmique de "SameGame").
Il a été bâti "from scratch" pour répondre strictement aux normes **Gymnasium** et pouvoir être alimenté par les grands algorithmes de Deep Reinforcement Learning (PPO, DQN, REINFORCE).

## 📦 Les 4 Environnements

L'architecture contient le package minimaliste exigé par les consignes (Phase Test & Production) :
- `core/envs/line_world.py` (Test Base 1D)
- `core/envs/grid_world.py` (Test Grid 2D)
- `core/envs/tic_tac_toe.py` (Test Multi-Agents Actifs)
- **`core/envs/colorpop.py` (Le Jeu Principal Solo Principal implémentant Gravité et Translations)**

## 🚀 Installation & Build

Projet configuré intégralement en python natif (Numpy & Pygame).

```bash
# Sous terminal Windows :
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 🎮 Jalon Intermédiaire (Exécuter les Démonstrations)

Vous pouvez valider le respect formel des règles du moteur physique (gravité descendante parfaite, translation vers la gauche des zones vides, destructions des blobs $>2$) avec les 2 scripts fondateurs :

```bash
# Jouer vous même avec la souris !
# Cliquez sur un groupe de cubes et observez l'effondrement visuel.
python play_human.py

# Benchmark Brute (CPU Bound)
# Lance 1000 parties du jeu via un agent purement stochastique afin d'observer 
# la vélocité matérielle (score "Parties / Seconde") et de vérifier que le reward fonctionne.
python simulate_random.py
```

## 🧠 Suite du Projet : L'Étape d'Apprentissage (DRL)

Dans la phase finale à venir, cette base sera branchée sur `Stable-Baselines3`.
Les graphes de performances devront balayer des échelles de `1K, 10K, 100K et 1M` de timesteps sur plusieurs architectures pour étudier les plafonds de Verre du modèle Tabulaire VS l'Acteur-Critique Convolutif.
