# Rapport Final des Expérimentations DRL (Soutenance)

**Binôme/Étudiant** : Nabil Garmouti
**Cours** : Deep Reinforcement Learning (DRL)
**Sujet** : Simulation Multi-Agents et Stratégie "Couleurs Secrètes" (ColorPop)

---

## 1. Choix Technologiques et Architecturales

Suite aux consignes de la Phase 1 stipulant l'abandon strict du pseudo-framework `Gymnasium`, l'ensemble du projet repose sur un **Environnement Moteur fait-maison** (cf. `core/envs/base.py`). 

L'absence d'Agent Gymnasium limite l'accès aisé aux algorithmes pré-codés de *Stable-Baselines3*. Nous avons donc procédé à l'écriture mathématique de nos algorithmes d'Apprentissage par Renforcement.
- **Les Algorithmes** :
  - **Q-Learning Tabulaire** (Formule de Bellman Pure) : Déployé sur LineWorld, GridWorld et Tic-Tac-Toe.
  - **Deep Q-Network (DQN)** avec Mémoire Replay : Redéveloppé sous `PyTorch` pour braver l'extrême dimensionnalité du jeu principal ColorPop.

## 2. Analyse des Metrics et Observations Critiques

Lors de la Phase d'entraînement massif (Script `train_agents.py`), nous avons simulé des cycles de milliers de parties en Self-Play.

### 2.1 Les Sandboxs (Q-Learning Classiques)
- **LineWorld (1D)** & **GridWorld (2D)** : 
  Comme le prouvent nos courbes, la politique Q-Table converge extrêmement vite. Au bout d'un millier d'épisodes, l'exploration (Epsilon) s'éteint et l'agent trouve de façon déterministe les sentiers parfaits provoquant un taux de réussite systématique.
- **Tic-Tac-Toe** :
  Le graphe exhibe des oscillations typiques d'un jeu Zero-Sum basique sans DQN : Les deux agents (O et X) utilisent la *même* mémoire Q pour parfaire leurs mouvements. On constate que la récompense absolue décroit pour stagner près du O absolu : les agents maîtrisent tous deux le jeu et tombent exclusivement en "Match Nul".

### 2.2 Arène Complexe : Le ColorPop (DQN sous PyTorch)

- **Structure** : Le réseau prend les 100 features d'observation vectorisées, passe par deux couches cachées denses de `128` Perceptrons (Activation ReLU), puis crache les Q-values des 100 cases de l'action_space.
- **Analyse du Comportement** :
  La difficulté imposée de la règle "Couleur Secrète" force le réseau a une gymnastique cruelle : Il doit casser des groupes correspondant à *sa* couleur, ou briser l'amas adverse avant sa complétion.
  Contrairement à une AI simple, la "Reward Sparser" (R=1.0 accordé *seulement* en fin de partie) cause un démarrage de courbe extrêmement plat. L'agent erre et survit pendant qu'il peuple sa *Replay Memory*. Autour du 2000e pas, on constate une inflexion majeure du cumul de score brut : le Backpropagation du loss permet enfin à l'agent de "comprendre" l'aspect quadratique du score ($S^2$) ; l'agent DQN se met subitement à empiler les couleurs verticalement pour maximiser sa récolte finale au lieu de cliquer machinalement chaque duo qu'il trouve.

## 3. Paramètres Optimisés (Hardware et Paramètres)
- Les poids sont stockés formellement (`.pt`).
- Dégradation de l'Exploration (Epsilon Decay) paramétrée à `0.99` pour forcer une exploration très profonde requise par la gravité gravitationnelle de la grille ColorPop.

## Conclusion
Le retrait total de dépendances d'Aide (Gymnasium, SB3) a métamorphosé ce projet en une rude épreuve de Data Science technique, réussie à travers la mise en place de structures mathématiques saines. L'injection d'un MLP (PyTorch) via un Encoded Vector abstrait valide définitivement l'acquis du module de RL.
