# Spécifications Phase 2 : Apprentissage Profond (DRL)

Ce document décrit l'architecture et les choix conceptuels de la seconde phase du projet : l'intégration d'un algorithme d'Intelligence Artificielle capable d'apprendre à jouer au Puissance 4 à l'aide de méthodes de Reinforcement Learning.

## 1. Cadre d'Apprentissage et Framework

Pour répondre aux normes académiques et industrielles, le développement "from scratch" d'algorithmes instables a été écarté au profit de **Stable-Baselines3 (SB3)** combiné à **PyTorch**. Cet outil est l'implémentation standardisée des algorithmes d'OpenAI.

Pour que l'environnement métier (*ConnectFourEnv*) puisse communiquer avec le cerveau SB3, l'environnement a été converti pour hériter de la classe officielle **`gymnasium.Env`** (successeur de l'historique *OpenAI Gym*).

### Déclaration mathématique des Espaces
- **Espace d'Observation (`observation_space`)** : Défini via `gymnasium.spaces.Box(low=-1, high=1)`. La matrice transmise au réseau conserve sa forme tensorielle `(6, 7)` avec des valeurs signées (`1` = nos jetons, `-1` = jetons de l'adversaire).
- **Espace d'Actions (`action_space`)** : Défini via `gymnasium.spaces.Discrete(7)`. Le réseau sort un tenseur symbolisant la probabilité de jouer dans l'une des 7 colonnes.

## 2. Le défi de l'Action Masking (Coups Illégaux)

Contrairement aux environnements simples (type *CartPole*), le jeu de Puissance 4 possède une restriction physique forte : **si une colonne est pleine, il est interdit d'y jouer.**

Un réseau de neurones standard (ex: MLP) va mathématiquement générer, durant son exploration initiale, des actions illégales (vouloir jouer dans la colonne 0 alors qu'elle est pleine).
Au lieu de créer un *MaskablePPO* particulièrement lourd à configurer, nous avons implémenté une mécanique de **Reward Shaping** éducatif dans l'environnement (`step()`) :

1. L'agent RL donne une action $A_t$.
2. L'environnement valide que l'action dépasse le plateau (coup invalide).
3. L'environnement met violemment fin à la partie (`terminated = True`).
4. **Pénalité massive** : L'environnement renvoie une récompense $R_t = -10.0$ (alors qu'une victoire n'offre que $+1.0$).

Grâce à cette mécanique psychologique de renforcement négatif massif, l'agent PPO déduit statistiquement en quelques milliers d'itérations qu'il ne doit **jamais** cibler un "mur" sous peine d'un Game Over immédiat.

## 3. Algorithme PPO (Proximal Policy Optimization)

Pour cette étape, notre champion (Baseline) est **PPO**.
- **Nature** : Algorithme *Actor-Critic* et *On-Policy*.
- **Avantage** : Il empêche les "mises à jour de politique" trop larges de l'Agent. Dans de nombreux algos RL de base, un robot qui apprenait très bien pouvait soudainement, sur un seul mauvais batch d'entraînement, désapprendre tout ce qu'il savait (Catastrophic Forgetting). PPO bloque mathématiquement cette dérive.
- **Réseau de neurones** : Nous utilisons un Multi-Layer Perceptron (MLP). Pour aller plus loin (Phase 3 possible), on pourrait remplacer la politique `MlpPolicy` par une `CnnPolicy` (Convolutional Neural Network) pour que l'agent "voit" la grille 6x7 avec plus d'acuité géométrique.

## 4. Protocole d'Expérimentation et Métriques (Rendu)

Toutes les expérimentations menées sur `train.py` enregistrent leurs traces métriques dans le dossier `./tensorboard_logs/`.

**Métriques suivies par le Professeur / Soutenance :**
1. **`rollout/ep_rew_mean`** (TensorBoard) : Prouve que l'agent obtient de meilleures moyennes de points avec l'expérience.
2. **`rollout/ep_len_mean`** (TensorBoard) : Démontre la durée des parties. Un agent malin "tue" la partie rapidement quand il gagne.
3. **Winrate (%)** (via `evaluate.py`) : Script de validation empirique faisant s'affronter N fois notre Modèle zippé contre notre simple Agent purement Aléatoire pur pour objectiver l'apprentissage.

## 5. Reproductibilité (Workflow)

Pour assurer la reproduction des résultats (critère de soutenance) :
```bash
# 1. Installer le framework
pip install stable-baselines3[extra] gymnasium tensorboard

# 2. Entraîner le modèle PPO pour N itérations (Exemple: 100 000)
python train.py

# 3. Récupérer le pourcentage de victoires final vs Machine
python evaluate.py

# 4. Héberger son propre serveur local de Graphiques Expérimentaux
tensorboard --logdir ./tensorboard_logs/
```
