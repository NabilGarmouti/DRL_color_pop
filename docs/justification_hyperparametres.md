# Justification des Hyperparamètres

*Ce document présente la méthodologie de choix des hyperparamètres pour chaque famille d'algorithmes, en s'appuyant sur les conventions établies par la littérature académique et les publications originales.*

---

## 1. Famille Value-Based (DQN, Double DQN, DDQN-ER, DDQN-PER)

| Paramètre | Valeur | Justification |
|---|---|---|
| **Learning Rate** | 0.001 | Valeur par défaut de l'optimiseur Adam (Kingma & Ba, 2015). Recommandée par DeepMind dans le papier DQN original (Mnih et al., 2015) pour les environnements discrets. |
| **Gamma (γ)** | 0.99 | Discount factor élevé car nos jeux ont des horizons temporels longs (jusqu'à 100 coups dans ColorPop). Un γ proche de 1.0 force l'agent à planifier à long terme plutôt qu'à chercher des gains immédiats. |
| **Epsilon initial** | 1.0 | L'agent commence en exploration pure (100% aléatoire) pour découvrir l'espace d'états sans biais. |
| **Epsilon decay** | 0.9995 | Décroissance progressive. Après ~5000 épisodes, epsilon atteint ~0.08 (quasi-exploitation). Ce rythme permet une transition douce entre exploration et exploitation. |
| **Epsilon min** | 0.01 | On conserve 1% d'exploration résiduelle pour éviter que l'agent ne se bloque dans un optimum local. |
| **Batch size** | 64 | Standard de la littérature DQN. Assez grand pour stabiliser les gradients, assez petit pour la mémoire RAM. |
| **Memory Replay** | 100 000 | Taille du buffer recommandée par Mnih et al. (2015). Permet de stocker suffisamment d'expériences pour décorréler les transitions temporelles. |

### Spécifique au PER (Prioritized Experience Replay)
| Paramètre | Valeur | Justification |
|---|---|---|
| **Alpha (α)** | 0.6 | Contrôle le degré de priorisation. α=0 = uniforme, α=1 = priorité pure. La valeur 0.6 est celle recommandée par Schaul et al. (2016) dans le papier original du PER. |
| **Beta (β)** | 0.4 → 1.0 | Correction de biais d'importance sampling. β commence bas et augmente linéairement vers 1.0 au fil de l'entraînement, conformément à Schaul et al. (2016). |

---

## 2. Famille Policy-Based (REINFORCE, Baseline, Actor-Critic)

| Paramètre | Valeur | Justification |
|---|---|---|
| **Learning Rate** | 0.0001 | Les méthodes Policy Gradient sont notoirement instables avec des LR élevés (Williams, 1992). Un LR 10× plus bas que les DQN garantit des mises à jour de politique douces et progressives. |
| **Gamma (γ)** | 0.99 | Identique aux Value-Based : vision long terme pour des jeux à horizon étendu. |

**Pourquoi un LR plus bas que les DQN ?**
Les DQN optimisent une fonction de valeur Q(s,a) qui est relativement stable (régression). Les méthodes Policy Gradient optimisent directement la politique π(a|s) via le théorème du gradient de politique. Une mise à jour trop agressive de la politique peut faire "oublier" brutalement tout ce que l'agent a appris (catastrophic forgetting). D'où le LR conservateur de 0.0001.

---

## 3. PPO (Proximal Policy Optimization)

| Paramètre | Valeur | Justification |
|---|---|---|
| **Learning Rate** | 3×10⁻⁴ | Valeur recommandée par Schulman et al. (2017) dans le papier original de PPO. Légèrement plus haute que REINFORCE car le mécanisme de clipping protège contre les mises à jour trop brutales. |
| **Clip Epsilon** | 0.2 | Le ratio de probabilité π_new/π_old est clippé dans [0.8, 1.2]. C'est la valeur standard du papier PPO. Elle empêche la politique de changer de plus de 20% en une seule mise à jour. |
| **K Epochs** | 10 | Nombre de passes d'optimisation sur le même batch de données. 10 est le standard PPO — assez pour extraire de l'information, pas assez pour overfitter sur un seul batch. |
| **Update Every** | 512 | L'agent accumule 512 transitions avant de lancer une mise à jour. Cela stabilise l'estimation de l'avantage (advantage function) en moyennant sur un large échantillon. |

---

## 4. Famille DeepMind (Expert Apprentice, AlphaZero, MuZero, MuZero Stochastique)

| Paramètre | Valeur | Justification |
|---|---|---|
| **Learning Rate** | 0.001 | Ces architectures utilisent des réseaux de neurones pour apprendre des représentations latentes (MuZero) ou pour imiter un expert (Expert Apprentice). Le LR standard Adam est approprié car l'apprentissage est supervisé ou semi-supervisé, pas purement RL. |

---

## 5. Synthèse de la Méthodologie

Notre approche de sélection des hyperparamètres suit une démarche en 3 étapes :

1. **Initialisation par la littérature** : Chaque hyperparamètre est initialisé à la valeur recommandée dans le papier académique original de l'algorithme (DQN: Mnih 2015, PER: Schaul 2016, PPO: Schulman 2017).

2. **Adaptation à l'environnement** : Le gamma est fixé à 0.99 pour tous les agents car nos environnements (LineWorld, GridWorld, TicTacToe, ColorPop) ont des horizons temporels variables mais généralement longs (3 à 100+ coups).

3. **Validation empirique** : Les résultats des benchmarks à 1 000, 10 000 et 100 000 épisodes confirment que les agents convergent correctement avec ces valeurs, validant ainsi nos choix initiaux.

## Références
- Mnih, V. et al. (2015). *Human-level control through deep reinforcement learning*. Nature, 518.
- Schaul, T. et al. (2016). *Prioritized Experience Replay*. ICLR.
- Schulman, J. et al. (2017). *Proximal Policy Optimization Algorithms*. arXiv.
- Kingma, D. & Ba, J. (2015). *Adam: A Method for Stochastic Optimization*. ICLR.
- Williams, R. J. (1992). *Simple statistical gradient-following algorithms for connectionist reinforcement learning*. Machine Learning, 8.
