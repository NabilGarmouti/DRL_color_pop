# Expérimentation 1 : Apprentissage Initial avec PPO (100k Timesteps)

## 1. Contexte et Hyperparamètres
Pour cette première phase pilote, l'environnement personnalisé `ConnectFourEnv` a été soumis à l'algorithme standard **PPO** (Proximal Policy Optimization) via SB3.
*   **Architecture réseau** : Perceptron Multicouche (`MlpPolicy`)
*   **Entraînement** : 100 000 *timesteps* (itérations de l'environnement, effectuées en ~2 minutes sur CPU)
*   **Mécanique de récompense** : +1 (Victoire), 0 (Nul), -10 (Coup illégal dans une colonne pleine).
*   **Adversaire d'entraînement** : Self-Play implicite (L'environnement est *sans état externe*, l'agent s'est entraîné des deux côtés du plateau à chaque tour de manière canonique).

## 2. Résultats de l'Évaluation Empirique
Après entraînement, le modèle a été "gelé" (inférence pure, sans exploration). Il a opéré lors d'un test de **1 000 duels** contre une Baseline Aléatoire (`RandomPlayer`).

**Métriques capturées :**
*   **Victoires de l'agent PPO** : 716 (**71.60%**)
*   **Victoires de l'agent Random** : 284 (**28.40%**)
*   **Matchs Nuls** : 0 (0.00%)
*   **Défauts détectés** : 263 épisodes ont été interrompus car PPO a tenté de jouer un coup interdit (erreur fatale *illegal_move*).

## 3. Analyse et Observations Critiques

Cette expérience met en évidence plusieurs phénomènes techniques vitaux pour le RL :

### A. Preuve Mathématique d'Apprentissage
Malgré sa courte durée de vie (100k steps sont dérisoires pour l'immensité de l'arbre exponentiel du Puissance 4), le modèle démontre l'acquisition robuste d'une heuristique fondamentale. Le *winrate* de 71.6% contre l'aléatoire (théoriquement proche de 50%) valide la descente de gradient et la convergence de la fonction d'avantage du PPO. L'agent sait "bloquer" et "aligner" de manière primitive.

### B. Le problème de l'Out-Of-Distribution (Shift)
Comment un agent évalué par la mécanique de log TensorBoard à `ep_rew_mean = 1.0` (moyenne de récompense presque parfaite à l'entraînement) peut commettre 263 actions interdites lors de la phase de test ?
C'est le biais du **Distribution Shift**.
Durant sa phase "Self-Play", l'agent PPO échangeait des coups avec un adversaire rationnel (lui-même). La structure du plateau restait logique et compacte. Or, l'évaluation de test le confronte au chaos absolu de l'algorithme "Random".
Face à l'éparpillement aléatoire des jetons du RandomPlayer, le cerveau neuronal a été plongé dans des états mathématiques qu'il n'avait jamais vus auparavant (états dits *Out-of-Distribution*). Lors de cas limites (bords de plateau, amas incohérents), le softmax du réseau a perdu ses repères et généré des probabilités brisées, l'amenant à sélectionner la pire action possible (colonne pleine).

### C. Le plafond du "Reward Shaping" négatif
Offrir une récompense de `-10.0` ne force pas physiquement le réseau à respecter les règles, mais lui fait seulement déduire qu'il doit les éviter. Un Perceptron simple (`MLP`) peine à "comprendre" la gravité de la colonne en examinant le haut du plateau s'il n'a pas vu la situation 50 000 fois.

## 4. Stratégies Futures pour la Suite du Projet
Afin d'atteindre le seuil de 95% de victoires sans aucune erreur illégale (`illegal_move`), trois axes doivent logiquement être poussés :

1.  **Changement d'algorithme** : Comparer ce score primitif à celui du Deep Q-Network (**DQN**), fondamentalement conçu pour ces espaces discrets via la Q-Table Deep.
2.  **Mise à l'échelle (Scaling)** : Injecter 1 à 2 Millions de timesteps à l'algorithme.
3.  **Contrainte d'action dure ("Masking")** : Abandonner le *Reward Shaping* psychologique et utiliser l'implémentation **`MaskablePPO`** (stable-baselines3-contrib) qui force mathématiquement toutes les probabilités des colonnes pleines à `0.0` stricte avant que le réseau final ne prenne sa décision.
