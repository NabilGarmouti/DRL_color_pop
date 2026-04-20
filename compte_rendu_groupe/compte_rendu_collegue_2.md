# Compte Rendu — Collègue 2 (Fichier Excel "à remplir_drl")

> **Date :** ~19 Avril 2026  
> **Source :** Captures d'écran du fichier de suivi Excel (Feuilles : LISTE DES AGENTS, HYPERPARAMÈTRES, CONFIGURATION, RÉSULTATS)

Ce document retranscrit les attentes et les cases à remplir définies par la deuxième collègue dans son fichier de suivi global.

---

## 1. Feuille : LISTE DES AGENTS

| Agent / Algorithme | Type | Statut | Paramètres actuels | Recommandation | Compatibilité (env) | Explication (très simple) | Commentaires |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Random** | Non training | Fait | Aucun | Aucune | Baseline tous env | L'agent joue totalement au hasard, sans réfléchir | Point de comparaison |
| **TabularQLearning** | Training | Fait | `lr=0.1, gamma=0.99, epsilon_decay=0.995, min_eps=0.01` | Ralentir decay si long training | Idéal: petits env | Apprend une table "si je suis dans cet état -> quelle action est la meilleure" | Ne passe pas à l'échelle |
| **DeepQLearning** | Training | Fait | `lr=0.001, gamma=0.99, batch=64, buffer=10k, MLP 2x128` | Augmenter buffer | Idéal: ColorPop | Utilise un réseau de neurones pour approximer la meilleure action | Adapté aux gros problèmes |
| **DoubleDeepQLearning** | Training | Fait | `lr=0.001, gamma=0.99` | Ajouter replay buffer | Idéal: ColorPop | Version améliorée du DQN pour éviter les erreurs d'estimation | Plus stable que DQN |
| **DoubleDeepQLearningWithExperienceReplay** | Training | Partiel | `batch=64` | Compléter implémentation | Idéal: ColorPop | Apprend en rejouant ses anciennes expériences | Meilleure mémoire |
| **DoubleDeepQLearningWithPrioritizedExperienceReplay** | Training | Partiel | `alpha=0.6` | Ajouter beta | Idéal: ColorPop | Rejoue surtout les situations importantes (ex. erreurs critiques) | Apprentissage plus efficace |
| **REINFORCE** | Training | Fait | `lr=0.001, gamma=0.99, MLP 2x128` | Baisser lr si instable | Idéal: petits jeux | Apprend directement une stratégie globale en regardant le résultat final | Simple mais instable |
| **REINFORCE with mean baseline** | Training | Fait | `lr=0.001, gamma=0.99` | Aucune critique | Mieux que REINFORCE | Même principe mais corrige les erreurs pour être plus stable | Moins de variance |
| **REINFORCE with Baseline Learned by a Critic** | Training | Vide | Aucun | Implémenter critic | Idéal: ColorPop | Ajoute un "coach" qui dit si une action est bonne ou mauvaise | Meilleur feedback |
| **PPO A2C style** | Training | Fait | `lr=3e-4, gamma=0.99, clip=0.2, epochs=4, update=512` | Augmenter epochs | Idéal: ColorPop | Apprend progressivement sans faire de gros changements brusques | Très stable |
| **RandomRollout** | Non training | Fait | `simulations_per_action=10` | Augmenter simulations | Idéal: jeux courts | Test plusieurs parties au hasard avant de choisir une action | Simple mais limité |
| **Monte Carlo Tree Search (UCT)** | Non training | Fait | `num_simulations=1000, c=sqrt(2)` | Utiliser limite temps | Idéal: ColorPop | Simule beaucoup de futurs possibles pour choisir le meilleur coup | Très puissant mais lent |
| **Expert Apprentice** | Training | Partiel | `CrossEntropyLoss` | Créer dataset avec MCTS | Pré-training | Colorie le comportement d'un expert (MCTS) pour apprendre plus vite | Transition vers RL |
| **Alpha Zero** | Training | Vide | `MLP policy + value` | Implémenter MCTS + NN | Idéal: ColorPop | Combine réseau + simulation pour devenir extrêmement fort | Très puissant |
| **MuZero** | Training | Vide | `Dynamics, Predict, Represent` | Construire modèle interne | Idéal: ColorPop | Apprend à simuler le jeu sans connaitre les règles | Très avancé |
| **MuZero stochastique** | Training | Vide | `Dynamics, Predict, Represent` | Étendre MuZero | Idéal: ColorPop | Comme MuZero mais gère l'aléatoire | Version encore plus avancée |

---

## 2. Feuille : HYPERPARAMÈTRES

*Note : De nombreuses cases affichent "mettre valeur réelle ou vide" ou "Non implémenté", invitant à remplir le tableau final avec les valeurs exactes des expériences.*

| Agent / Algorithme | Type (train) | Learning_rate | Gamma | Epsilon / Exploration | Batch_size | Replay_buffer | Autres |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Random** | Non | - | - | - | - | - | Aucun |
| **TabularQLearning** | Oui | 0.1 | 0.99 | `epsilon_decay=0.995 ; min_eps=0.01` | - | - | Table Q |
| **DeepQLearning** | Oui | 0.001 | 0.99 | - | 64 | 10000 | MLP 2x128 |
| **DoubleDeepQLearning** | Oui | 0.001 | 0.99 | - | - | - | Double réseau |
| **DoubleDeepQLearningWithExperienceReplay** | Oui | *à remplir* | *à remplir* | - | 64 | - | Base DDQN |
| **DoubleDeepQLearningWithPrioritizedExperienceReplay** | Oui | *à remplir* | *à remplir* | - | - | 10000 | alpha=0.6 |
| **REINFORCE** | Oui | 0.001 | 0.99 | - | - | - | MLP 2x128 |
| **REINFORCE with mean baseline** | Oui | 0.001 | 0.99 | - | - | - | Baseline |
| **REINFORCE with Baseline Learned by a Critic** | Oui | *à remplir* | *à remplir* | *à remplir* | *à remplir* | *à remplir* | Non implémenté |
| **PPO A2C style** | Oui | 3.00E-04 | 0.99 | - | - | - | clip=0.2 ; epochs=4 ; update=512 |
| **RandomRollout** | Non | - | - | - | - | - | simulations=10 |
| **Monte Carlo Tree Search (UCT)** | Non | - | - | - | - | - | num_sim_1000 ; c=sqrt(2) |
| **Expert Apprentice** | Oui | *à remplir* | *à remplir* | - | - | - | CrossEntropyLoss |
| **Alpha Zero** | Oui | *à remplir* | *à remplir* | - | - | - | Non implémenté |
| **MuZero** | Oui | *à remplir* | *à remplir* | - | - | - | Non implémenté |
| **MuZero stochastique** | Oui | *à remplir* | *à remplir* | - | - | - | Non implémenté |

---

## 3. Feuille : CONFIGURATION - colorpop

**Règles définies dans le fichier :**
- **Episodes_train** = combien de parties d'entraînement vous lancez
- **Checkpoints** = moments où vous mesurez les performances
- **Nb_parties_eval** = combien de parties vous utilisez pour calculer une moyenne
- **Seed** = valeur fixée pour rendre les tests reproductibles

| Agent / Algorithme | Type (train) | Statut | Environnement | Episodes_train | Checkpoints | Nb_parties_eval | Seed |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Random** | Non | Fait | ColorPop | 0 | Pas d'entraînement | *à remplir* | *à remplir* |
| **TabularQLearning** | Oui | Fait | ColorPop | *à remplir* | 1000/10000/100000 | *à remplir* | *à remplir* |
| **DeepQLearning** | Oui | Fait | ColorPop | *à remplir* | 1000/10000/100000 | *à remplir* | *à remplir* |
| **DoubleDeepQLearning** | Oui | Fait | ColorPop | *à remplir* | 1000/10000/100000 | *à remplir* | *à remplir* |
| **DoubleDeepQLearningWithExperienceReplay** | Oui | Partiel | ColorPop | *à remplir* | 1000/10000/100000 | *à remplir* | *à remplir* |
| **DoubleDeepQLearningWithPrioritizedExperienceReplay** | Oui | Partiel | ColorPop | *à remplir* | 1000/10000/100000 | *à remplir* | *à remplir* |
| **REINFORCE** | Oui | Fait | ColorPop | *à remplir* | 1000/10000/100000 | *à remplir* | *à remplir* |
| **REINFORCE with mean baseline** | Oui | Fait | ColorPop | *à remplir* | 1000/10000/100000 | *à remplir* | *à remplir* |
| **REINFORCE with Baseline Learned by a Critic** | Oui | Vide | ColorPop | *à remplir* | 1000/10000/100000 | *à remplir* | *à remplir* |
| **PPO A2C style** | Oui | Fait | ColorPop | *à remplir* | 1000/10000/100000 | *à remplir* | *à remplir* |
| **RandomRollout** | Non | Fait | ColorPop | 0 | Pas d'entraînement | *à remplir* | *à remplir* |
| **Monte Carlo Tree Search (UCT)** | Non | Fait | ColorPop | 0 | Pas d'entraînement | *à remplir* | *à remplir* |
| **Expert Apprentice** | Oui | Partiel | ColorPop | *à remplir* | 1000/10000/100000 | *à remplir* | *à remplir* |
| **Alpha Zero** | Oui | Vide | ColorPop | *à remplir* | 1000/10000/100000 | *à remplir* | *à remplir* |
| **MuZero** | Oui | Vide | ColorPop | *à remplir* | 1000/10000/100000 | *à remplir* | *à remplir* |
| **MuZero stochastique** | Oui | Vide | ColorPop | *à remplir* | 1000/10000/100000 | *à remplir* | *à remplir* |

---

## 4. Feuilles : RÉSULTATS . Line World / Grid World / TicTacToe / ColorPop

Les 4 feuilles de résultats partagent exactement la même structure. Elles servent de base pour recueillir les données extraites par le script de benchmark.

**Colonnes attendues pour chaque environnement :**
- **Agent / Algorithme**
- **Type** (Non / Oui)
- **Statut**
- **Environnement** (Line World, Grid World, TicTacToe, ColorPop)
- **Episodes_train évalués** (*ex: 1000, 10000*)
- **Score_moyen**
- **Longueur_moyenne**
- **Temps_par_coup**
- **Observation** (Champ libre pour analyse des résultats)

*Note : Pour les algorithmes GAFAM (Alpha Zero, MuZero) sur les petits environnements (Line/Grid World), les cases sont définies à "laisser vide" car ils sont overkill et non pertinents pour des environnements 1D/2D simples.*
