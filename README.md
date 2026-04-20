# Deep Reinforcement Learning (DRL) - ColorPop Multi-Agents

Ce projet est l'aboutissement du module DRL. Il est séparé des frameworks externes contraignants (Gymnasium, SB3) pour proposer une architecture saine, from-scratch, validant des concepts de Self-Play et de masquage légal.

## Installation et Reproduction des Paramètres (Rendu Final) 

Pour valider le code lors de la correction :

1. Installez les librairies du socle mathématique :
```bash
pip install -r requirements.txt
```
*(Contient NumPy, PyGame, PyTorch pour les agents neuronaux et Matplotlib pour les tracés d'évaluation)*.

## Commandes Centrales

### 1. Entraîner les intelligences Artificielles (Construction du Réseau)
Executez le moteur de calcul massif qui va faire s'affronter les I.A contre elle-même par millions de combinaisons sous vos yeux :
```bash
python train_agents.py
```
*Génère les poids neuronaux `.pt` dans `docs/models` et les scores logs dans `docs/metrics_data`*.

## 📚 Arsenal Algorithmique Inclus (Conforme au Syllabus)
La bibliothèque `core/algorithms/` contient les implémentations "From-Scratch" (Sans module pré-mâché bas-niveau) de l'intégralité des spectres de RL demandés :
1. **Value-Based** : Tabular Q-Learning, DQN, Double DQN (avec et sans Replay buffer classique / Prioritized PER).
2. **Policy-Based** : REINFORCE (Vanilla, Mean-Baseline, Actor-Critic) et State of The Art P.P.O (Proximal Policy Optimization).
3. **Plannification (Arbres)** : Random Rollout et algorithme absolu MCTS (Monte Carlo Tree Search avec noeuds UCB1).
4. **Architectures Hybrides GAFAM** : Mode Expert Apprentice, structuration d'hybridation "AlphaZero" et Espace Latent (Dynamique Cachée Stochastique) de type "MuZero".

## 📊 Laboratoire de Benchmarking Empirique (Syllabus)
Pour prouver au correcteur que les 16 algorithmes ne sont pas que du mythe mais s'exécutent réellement en mesurant (Temps d'exécution, Longueur de partie, Score sans exploration aux Jalons 1k, 10k, 100k), lancez la grande Usine à Benchmarks :

```bash
python benchmark_runner.py
```
> Sélectionnez la famille désirée. Le script tournera (très) longuement et exportera un fichier `docs/metrics_data/[NOM_ALGO]_benchmark.csv` propre, contenant les données agrégées pour votre feuille Excel.

### 2. Générer les Graphiques de Performance (Training classique)
Demandez à Matplotlib de lire les logs d'apprentissage générés précédemment, pour construire les belles courbes du "Learning Rate" :
```bash
python utils/metrics_generator.py
```

### 3. Jouer contre la Bête (Démonstration Soutenance)
La preuve Ultime ! Lancez l'interface utilisateur. Sélectionnez l'option '4' pour jouer au ColorPop face-à-face. Si un réseau de neurone entraîné PyTorch (`.pt`) a été repéré par le script, vous l'affronterez directement. S'il n'y en a pas, l'I.A Adverse sera stochastique (Random).
```bash
python launcher.py
```
