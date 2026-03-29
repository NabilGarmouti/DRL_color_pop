# Rapport d'Étape 1 : Le Socle Environnemental (Validation Jalon 1)

Ce document a pour but de synthétiser le travail accompli sur la première phase du projet.

## 1. Le "Pivot" : Choix Stratégique de l'Environnement

Nous avons choisit : **ColorPop (Mode Solo)**.

**Pourquoi ColorPop (Solo) ?**
- **Action Déterministe Visuelle** : *ColorPop* est une matrice 2D extrêmement pure (des couleurs représentées par des entiers de `0` à `5`).
- **Idéal pour l'Évaluation Solo** : L'IA est évaluée face à la "Gravité" des cubes et non contre un adversaire. Elle cherche à casser des groupes (Combo) pour pulvériser son propre Score Cumulé (qui servira de Métrique Reward parfaite).
- **Le Reward Shaping Intégré** : L'I.A aura une punition absolue de `-10.0` si elle clique sur un cube isolé (illegal move), bloquant naturellement l'apprentissage d'actions invalides par simple renforcement négatif.

## 2. Jalon 1 Accompli à 100% (Ce qu'il y a dans le code)

Le projet couvre actuellement au mot près le *"1er Gameplay choisi Implémenté"* :

1. **Les 3 Environnements de "Tests obligatoires" :** (Garantie Anti-bug pour tester les algos).
   - `core/envs/line_world.py` (Navigation vectorielle 1D simple)
   - `core/envs/grid_world.py` (Navigation 2D spatiale)
   - `core/envs/tic_tac_toe.py` (Pour valider les inversions asynchrones Joueur/Adversaire).
   
2. **Le Jeu Principal (`ColorPop`) :** 
   - `core/envs/colorpop.py` intègre toute la physique algorithmique : Parcour BFS (Breadth-First Search) pour trouver les cubes mitoyens, effondrement gravitaire (vertical), et Shift matriciel (les colonnes se décalent à gauche quand elles sont vidées).

3. **Les Livrables de Démonstration Exigés :**
   - **Performance (Benchmarking)** : Le script `simulate_random.py` fait tourner le moteur à la vitesse fulgurante de plus de ~60 parties complètes par seconde par l'agent aléatoire pur.
   - **Démo Humaine** : Le script `play_human.py` ouvre l'interface Graphique Pygame (`ui/colorpop_gui.py`) pour tester soi-même les limites du jeu.

4. **La Doctrine Théorique (Vecteurs) :**
   - Rédigée dans le document `docs/specifications.md`. L'État est une "Box 2D" lisible par réseau convolutif, l'Action est un Tensor plat (Discrete).

## 3. Architecture MLOps / Repository

```text
/drl/
┣ core/               # Le dossier vital du DRL
┃ ┣ envs/             # Les 4 moteurs physiques
┃ ┣ player.py         # Le template abstrait d'I.A. et de bot
┣ docs/               # L'analyse critique et specifications
┣ ui/                 # Isolation de l'Interface Graphique
┣ simulate_random.py  # Le banc d'essai vitesse pure CPU
┗ play_human.py       # Le banc d'essai IHM humain
```

## 4. Prochaines Étapes (Le Jalon 2) : L'Apprentissage Profond

Maintenant que l'Environnement (MDP) est certifié stable, nous attaquerons la suite : **Instancier une liste d'Agorithmes de RL standards** (Random, Tabulaire, DeepQLearning, PPO) pour leur faire jouer 1 000, 10 000, et 100 000 coups. 
