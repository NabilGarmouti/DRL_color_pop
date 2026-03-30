# ColorPop - Projet Deep Reinforcement Learning

Ce projet est une implémentation complète du jeu de réflexion "ColorPop". 
Le moteur du jeu a été développé pour pouvoir être directement utilisé par les algorithmes d'Apprentissage (PPO, DQN, REINFORCE, etc.).

##  Les 4 Environnements (Règles et Encodings)


### 1. Line World (Le chemin en 1D)
- **Règle :** C'est un monde en ligne droite. Le joueur doit avancer jusqu'au bout de la ligne à droite le plus vite possible (-0.01 point de pénalité par mouvement pour l'obliger à faire vite).
- **État (Ce que l'IA voit) :** Un simple chiffre (ex: "Je suis sur la Case 3").
- **Action (Ce que l'IA fait) :** Un choix entre 2 boutons (0 = Reculer, 1 = Avancer).

### 2. Grid World (Le Labyrinthe en 2D)
- **Règle :** C'est une grille carrée. Le joueur commence en haut à gauche et doit trouver la sortie en bas à droite le plus vite possible.
- **État :** Deux simples chiffres (ex: "Je suis sur la Ligne 2, Colonne 3").
- **Action :** Un choix entre 4 boutons (0=Haut, 1=Bas, 2=Gauche, 3=Droite).

### 3. Tic-Tac-Toe (Le Morpion Multi-Joueurs)
- **Règle :** Aligner 3 pions pour gagner la partie.
- **État :** Un tableau 3x3 avec des `1` (nos pions), des `-1` (les pions ennemis) et des `0` (les cases vides).
- **Action :** Un choix entre 9 boutons (les 9 cases de la grille). Si on clique sur une case déjà pleine, l'action est refusée.

### 4. ColorPop (Notre Jeu Principal)
- **Règle du jeu :** Cliquer sur des groupes de blocs de la même couleur pour les détruire et gagner un max de points. Plus le groupe est grand, plus le score grossit vite. Attention, si le joueur clique sur un bloc isolé ou une case vide, il perd brutalement 10 points ! La gravité fait ensuite tomber les blocs du dessus pour boucher les trous.
- **État :** Une grande grille semblable à un fichier Excel (ex: 10x10) où chaque couleur est remplacée par un chiffre (1=Rouge, 2=Vert...). 
- **Action :** Un choix de boutons égal à la taille de la grille (ex: 100 boutons pour une grille de 100 cases). L'I.A appuie sur le bouton 42, et le jeu clique sur la case 42.

##  Installation & Build

Projet configuré intégralement en python natif (Numpy & Pygame).

```bash
# Sous terminal Windows :
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

##  Jalon Intermédiaire (Exécuter les Démonstrations)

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

##  Suite du Projet : L'Étape d'Apprentissage (DRL)

Dans la phase finale à venir, ce moteur physique sera alimenté par les algorithmes d'Apprentissage (ex: PPO, DQN, REINFORCE).
L'objectif sera d'extraire les métriques de performances (1K, 10K, 100K et 1M de parties) pour chaque architecture.
