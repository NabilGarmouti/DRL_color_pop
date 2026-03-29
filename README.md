# 🟦🟩 ColorPop DRL - Projet Machine Learning

Ce projet universitaire est une implémentation complète du jeu de réflexion solitaire "ColorPop". 
Le moteur du jeu a été spécialement développé pour pouvoir être directement utilisé par les algorithmes d'Apprentissage par Renforcement Profond étudiés en cours (PPO, DQN, REINFORCE, etc.).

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

Dans la phase finale à venir, ce moteur physique sera alimenté par les algorithmes d'Apprentissage par Renforcement Profond exigés par le cours (ex: PPO, DQN, REINFORCE) via les librairies PyTorch / TensorFlow.
L'objectif sera d'extraire les métriques de performances (1K, 10K, 100K et 1M de parties) pour chaque architecture, comme stipulé dans le Syllabus.
