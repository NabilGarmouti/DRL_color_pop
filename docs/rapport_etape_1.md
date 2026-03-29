# Rapport d'Étape 1 : Le Socle Environnemental (Validation Jalon 1)

Ce document a pour but de synthétiser le travail accompli sur la première phase du projet de Deep Reinforcement Learning (DRL) pour l'ESGI afin de faciliter le suivi d'équipe et la compréhension architecturale du code par tous les membres du groupe.

## 1. Le "Pivot" : Choix Stratégique de l'Environnement

Suite à la relecture attentive du `SyllabusDuProjet.pdf`, le choix initial du "Puissance 4" a été archivé (dossier `/archive_p4`) car il ne figurait pas dans la liste officielle des rendus exigés. Nous avons intégralement basculé sur le choix le plus pertinent offert par la liste : **ColorPop (Mode Solo)**.

**Pourquoi ColorPop (Solo) ?**
- **Action Déterministe Visuelle** : Comparé au *Quarto* où l'encodage est infernal (4 classes mathématiques par pièce), *ColorPop* est une matrice 2D extrêmement pure (des couleurs représentées par des entiers de `0` à `5`).
- **Idéal pour l'Évaluation Solo** : L'IA n'est évaluée que face à la "Gravité" des cubes et non contre un adversaire asymétrique. Elle cherche uniquement à casser des groupes (Combo) pour pulvériser son propre Score Cumulé (qui servira de Métrique Reward parfaite).
- **Le Reward Shaping Intégré** : L'I.A aura une punition absolue de `-10.0` si elle clique sur un cube isolé (illegal move), fermant la faille du Masking propre à `Stable-Baselines3`.

## 2. Jalon 1 Accompli à 100% (Ce qu'il y a dans le code)

Le projet technique couvre actuellement au mot près le *"1er Gameplay choisi Implémenté"* du Syllabus :

1. **Les 3 Environnements de "Tests obligatoires" :** (Garantie Anti-bug pour tester les algos avant l'entraînement long).
   - `core/envs/line_world.py` (Navigation vectorielle 1D simple)
   - `core/envs/grid_world.py` (Navigation 2D spatiale)
   - `core/envs/tic_tac_toe.py` (Pour valider les inversions asynchrones Joueur/Adversaire).
   
2. **Le Jeu Principal (`ColorPop`) :** 
   - `core/envs/colorpop.py` intègre toute la physique algorithmique : Parcour BFS (Breadth-First Search) pour trouver les cubes mitoyens, effondrement gravitaire (vertical), et Shift matriciel (les colonnes se décalent à gauche quand elles sont vidées).

3. **Les Livrables de Démonstration Exigés :**
   - **Performance (Benchmarking)** : Le script `simulate_random.py` fait tourner le moteur à la vitesse fulgurante de plus de ~60 parties complètes par seconde par l'agent aléatoire pur.
   - **Démo Humaine** : Le script `play_human.py` ouvre l'interface Graphique Pygame (`ui/colorpop_gui.py`) pour tester soi-même les limites du jeu.

4. **La Doctrine Théorique (Vecteurs) :**
   - Rédigée explicitement en langage naturel pour le Prof dans le document central `docs/specifications.md`. L'État est une "Box 2D" lisible par réseau convolutif, l'Action est un Tensor plat (Discrete).

## 3. Architecture MLOps / Repository

Si vous parcourez le code, voici où se trouve la logique (`Séparation of Concerns`) :
```text
/drl/
┣ core/               # Le dossier vital du DRL
┃ ┣ envs/             # Les 4 moteurs physiques héritant de Gymnasium.Env
┃ ┣ player.py         # Le template abstrait d'I.A. et de bot stochastique
┣ docs/               # L'analyse critique et specifications pour la soutenance
┣ ui/                 # Isolation de l'Interface Graphique (Pygame séparé du calcul)
┣ simulate_random.py  # Le banc d'essai vitesse pure CPU
┗ play_human.py       # Le banc d'essai IHM humain
```

## 4. Prochaines Étapes (Le Jalon 2) : L'Apprentissage Profond

Maintenant que l'Environnement (MDP) est certifié stable, nous attaquerons la suite exigée par le Syllabus : **Instancier une liste d'Agorithmes de RL standards** (Random, Tabulaire, DeepQLearning, PPO) pour leur faire jouer 1 000, 10 000, et 100 000 coups. 

Il sera vivement conseillé d'écrire un "Super-Script Automatique" pour balayer toutes ces expériences la nuit sans aucune intervention humaine, et exporter des courbes `TensorBoard` ou fichiers `.csv` pour vos Slides PowerPoint de soutenance.
