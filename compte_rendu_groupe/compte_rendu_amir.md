# Compte Rendu — Amir (Revue du Projet DRL)

> **Date :** ~19 Avril 2026  
> **Auteur :** Amir  
> **Objectif :** Audit de l'état d'implémentation des 16 algorithmes du syllabus, recommandations d'optimisation et compatibilité environnements.

---

## Tableau de Synthèse

| # | Agent / Algorithme | Statut | Paramètres Actuels | Recommandation (Optimisation / Implémentation) | Compatibilité & Environnements |
|---|---|---|---|---|---|
| 1 | **Random** | ✅ Fait | *Aucun* (Choix Moteur pur) | Aucune recommandation. C'est la baseline (pire joueur) indispensable pour comparer. | ✅ **Tous.** Sert juste de paillasson d'évaluation pour mesurer les gains réels des IA. |
| 2 | **TabularQLearning** | ✅ Fait | `lr=0.1`, `gamma=0.99`, `epsilon_decay=0.995`, `min_eps=0.01` | *Changement :* Le decay (`0.995`) est trop rapide pour de longues exécutions. Mettre `0.999` si entraînement sur 1 000 000 parties. | ✅ **Idéal :** Line World, Grid World, TicTacToe. ❌ **Non-adapté :** ColorPop (Le nombre de cas/tableaux possibles explose la RAM, la table Q devient infinie). |
| 3 | **DeepQLearning** | ✅ Fait | `lr=0.001`, `gamma=0.99`, `batch=64`, `Buffer 10k`, MLP 2x128 | *Changement :* Buffer de 10k trop faible pour ColorPop. Augmenter `maxlen=100_000`. Ajouter un Decay lent (ex: `0.9995`). | ✅ **Idéal :** ColorPop (Gère la haute dimensionnalité). ❌ **Non-adapté :** Line/GridWorld (Overkill, gaspillage de calcul). |
| 4 | **DoubleDeepQLearning** | ✅ Fait | `lr=0.001`, `gamma=0.99` | *Optimisation :* L'agent instancie son réseau sans Replay Buffer (Apprend sur la frame actuelle). Très instable, combiner de base avec le Replay Buffer. Limite la surestimation des scores finaux du jeu par rapport au DQN vanilla. | ✅ **Idéal :** ColorPop. |
| 5 | **DDQN with Experience Replay** | ⚠️ Partiel | `batch_size=64`. Déploie l'agent DDQN de base. | ⚠️ **À implémenter :** Copier la boucle `train_step` du DQN Vanilla mais en utilisant l'inversion des Target/Policy networks propre au DDQN. Rend l'apprentissage beaucoup plus homogène et robuste. | ✅ **Idéal :** ColorPop et gros environnements. |
| 6 | **DDQN with Prioritized Experience Replay (PER)** | ⚠️ Partiel | PER Buffer `alpha=0.6`, `capacity=10000` | ⚠️ **À implémenter :** Gérer le paramètre `beta` (Importance Sampling) qui augmente vers 1.0 au cours de l'entraînement pour corriger le biais du PER. Aidera l'agent à revoir plus souvent les états "rares" de fin de partie où le plateau se vide. | ✅ **Idéal :** ColorPop. |
| 7 | **REINFORCE** | ✅ Fait | `lr=0.001`, `gamma=0.99`, MLP 2x128 | *Optimisation :* C'est un pur Monte Carlo. Si ColorPop bloque on test, baisser `lr` à `0.0001` pour éviter que les gradients n'explosent en fin d'épisode. | ✅ **Idéal :** TicTacToe (Épisodes courts). ⚠️ **Non-adapté :** ColorPop (Récompense différée à la fin, l'agent ne saura pas "quel" coup l'a aidé parmi 100 coups, grosse variance). |
| 8 | **REINFORCE with mean baseline** | ✅ Fait | `lr=0.001`, `gamma=0.99` | *Optimisation :* L'agent actuel normalise avec `(returns - mean) / std`. Très bien. Revoir la Loss Function si vous basculez sur des environnements asynchrones. | Mieux que la version Vanilla. Utile sur ColorPop mais restera lent vis-à-vis d'un algorithme Value-Based (DQN). |
| 9 | **REINFORCE Baseline Learned by a Critic** | 🔴 Vide | *Aucun* | ⚠️ **À implémenter :** Ne réinventez pas la roue. Construisez le réseau à deux têtes de base (une tête politique, une tête de valeur scalaire) et utilisez `MSE(Critic, RécompenseRéelle)` pour entraîner le critic. | ✅ **Idéal :** ColorPop. L'Actor apprend à jouer de façon continue pendant que le Critic lui fait un feedback à chaque pas de temps. |
| 10 | **PPO A2C style** | ✅ Fait | `lr=3e-4`, `gamma=0.99`, `clip=0.2`, `epochs=4`, `update=512` | *Changement :* 4 `k_epochs` c'est très light. Passer à 10 pour plus d'exploitation du buffer. L'`update=512` est adapté pour un jeu de 100 steps/partie. | ✅ **Idéal :** ColorPop. C'est l'un des meilleurs algos possibles pour ce genre de Board Games sans adversaire (Single Player mode). |
| 11 | **RandomRollout** | ✅ Fait | `simulations_per_action=10` | *Changement :* 10 simulations par choix, c'est extrêmement basique. Augmenter à `100` ou `200` si la machine suit la cadence en temps de calcul. | ✅ **Idéal :** TicTacToe, ColorPop. ⚠️ **Attention :** Plus un jeu a de la profondeur, plus le pur RandomRollout s'approche des performances d'un agent aléatoire. |
| 12 | **Monte Carlo Tree Search (UCT)** | ✅ Fait | `num_simulations=1000`, `c_param=sqrt(2)` | *Optimisation :* Le `$C$` (Exploration UCB1) est classique. Mettre en place un chronomètre : "Stop au bout de 2 sec" plutôt que limite de simulations `1000`. | ✅ **Idéal :** ColorPop, TicTacToe. Algorithme redoutable pour la "Planification" mais extrêmement gourmand en ressources CPU. Mieux que DRL pur au début. |
| 13 | **Expert Apprentice** | ⚠️ Partiel | `CrossEntropyLoss()` | ⚠️ **À implémenter :** Ce cas d'usage nécessite de faire jouer MCTS 10 000 fois, de logger et faire un dataset des distributions PyTorch. L'Agent s'entraîne ensuite sur la classification de ses choix. | **Transition Stratégique.** S'utilise en pré-training sur ColorPop. L'agent gagne 3h d'inférence en copiant d'abord le MCTS, puis switch sur PPO. |
| 14 | **Alpha Zero** | 🔴 Vide | MLP simple Tête Value + Tête Policy | ⚠️ **À implémenter :** C'est le boss final. Remplacer l'étape de Rollout de l'arbre MCTS pour utiliser la tête `Value`, et guider la sélection de l'arbre par la tête `Policy`. | ✅ **Idéal :** ColorPop. Écrase absolument tout le reste si l'entraînement est suffisamment long et optimisé par GPU. |
| 15 | **MuZero (Standard et Stochastique)** | 🔴 Vide | `Dynamics`, `Predict`, `Represent` | ⚠️ **À implémenter :** Grosse ingénierie requise. Concevoir l'Espace Latent (le réseau encode l'état "image" ou vecteur, et c'est dans cet espace que l'exploration d'arbre a lieu). | **Le Meilleur.** L'Agent le plus autonome, mais le projet le plus fastidieux. S'il marche sur ColorPop, l'IA fera 20/20. |

---

## Résumé des Actions Prioritaires (selon Amir)

### ⚠️ Algorithmes à compléter / implémenter
1. **DDQN with Experience Replay** — Copier la boucle `train_step` du DQN en inversant Target/Policy networks.
2. **DDQN with PER** — Intégrer le paramètre `beta` (Importance Sampling).
3. **REINFORCE Baseline Learned by a Critic** — Construire le réseau Actor-Critic à deux têtes avec `MSE(Critic, Récompense)`.
4. **Expert Apprentice** — Faire jouer MCTS 10 000 fois, logger les distributions, entraîner l'apprenti par classification.
5. **Alpha Zero** — Remplacer le Rollout MCTS par les têtes Value/Policy du réseau.
6. **MuZero (Standard + Stochastique)** — Concevoir l'Espace Latent complet (Represent, Dynamics, Predict).

### 🔧 Paramètres à modifier
- **TabularQLearning** : `epsilon_decay` → `0.999`
- **DQN** : `maxlen` → `100_000`, decay → `0.9995`
- **PPO** : `k_epochs` → `10`
- **RandomRollout** : `simulations_per_action` → `100` ou `200`
