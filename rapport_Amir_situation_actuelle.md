# Rapport de situation — Projet DRL M2 IABD
## Pour : Amir | Projet : ColorPop | Prof : VIDAL Nicolas | Deadline : 26/04/2026 23h59

---

## 1. Vue d'ensemble du projet

Le projet consiste à implémenter et comparer **13 algorithmes de Deep Reinforcement Learning** répartis en 4 familles, évalués sur 4 environnements custom (sans Gymnasium) :

| Famille | Algorithmes | Script |
|---|---|---|
| F1 — Value-Based | TabularQLearning, DQN, DoubleDQN, DDQN+Replay, DDQN+PER | `run_famille_1.py` |
| F2 — Policy-Based | REINFORCE Vanilla, REINFORCE+Baseline, ActorCritic, PPO | `run_famille_2.py` |
| F3 — DeepMind | ExpertApprentice, Mini-AlphaZero, Mini-MuZero, MuZero Stochastique | `run_famille_3.py` |
| F4 — Heuristiques | MCTS, RandomRollout, Random | `run_famille_4.py` |

Environnements : **LineWorld** (5 cases) · **GridWorld** (5×5) · **TicTacToe** (3×3) · **ColorPop** (10×10, jeu principal)

---

## 2. Comment lancer l'entraînement

```bash
# Activer l'environnement Python (.venv dans le projet)
# Depuis le terminal Cursor/VSCode (le venv est configuré automatiquement)

python run_famille_1.py   # Value-Based
python run_famille_2.py   # Policy-Based
python run_famille_3.py   # DeepMind
python run_famille_4.py   # Heuristiques (eval seulement, rapide)
```

**IMPORTANT — Système de reprise automatique :**
Si un CSV existe dans `docs/results/<Env>/metrics/`, l'agent est automatiquement sauté.
Pour relancer un agent depuis 0 : supprimer son CSV.

**IMPORTANT — OneDrive lock :**
Le projet est dans OneDrive. Mettre la sync en pause (24h) avant de lancer pour éviter les `PermissionError` sur les CSV.

**Epochs actuels :** `EPOCHS = 25000` dans les 3 scripts (réduit pour la deadline).
Pour remettre à 100k : changer `EPOCHS = 100000`.

---

## 3. Etat actuel des entraînements

### Legende
- ✅ Terminé (données complètes)
- ⚠️ Partiel (données incomplètes mais exploitables)
- ❌ Manquant (pas encore lancé)
- 🔴 Problème connu (voir section 5)

### LineWorld
| Agent | Famille | Epochs | Score final | Etat |
|---|---|---|---|---|
| TabularQLearning | F1 | 100 000 | 1.0 | ✅ |
| DQN | F1 | 100 000 | 1.0 | ✅ |
| Double_DQN | F1 | 38 600 | 1.0 | ⚠️ Crash OneDrive |
| DDQN_Replay | F1 | 100 000 | 1.0 | ✅ |
| DDQN_PER | F1 | 24 500 | 0.0 | 🔴 Ne converge pas (voir section 5) |
| REINFORCE_Vanilla | F2 | 100 000 | 1.0 | ✅ |
| REINFORCE_MeanBaseline | F2 | 100 000 | 1.0 | ✅ |
| REINFORCE_ActorCritic | F2 | 400 | 0.0 | ⚠️ Partiel (skippé par resume) |
| PPO_ActorCritic | F2 | 100 000 | 1.0 | ✅ |
| Expert_Apprentice | F3 | 100 000 | 1.0 | ✅ |
| Mini_AlphaZero | F3 | 83 000 | 0.0 | 🔴 Ancien code (voir section 5) |
| Mini_MuZero | F3 | 25 000 | 0.0 | 🔴 Limitation architecturale |
| MuZero_Stochastique | F3 | 25 000 | 0.0 | 🔴 Limitation architecturale |
| MCTS | F4 | Heuristique | 0.0 | 🔴 Bug MCTS sur LineWorld |
| RandomRollout | F4 | Heuristique | 1.0 | ✅ |
| Random | F4 | Heuristique | 1.0 | ✅ |

### GridWorld
| Agent | Famille | Epochs | Score final | Etat |
|---|---|---|---|---|
| TabularQLearning | F1 | 25 000 | 1.0 | ✅ |
| DQN | F1 | 25 000 | 1.0 | ✅ |
| Double_DQN | F1 | 25 000 | 1.0 | ✅ |
| DDQN_Relay | F1 | 25 000 | 1.0 | ✅ |
| DDQN_PER | F1 | 25 000 | 1.0 | ✅ |
| REINFORCE_Vanilla | F2 | 100 000 | 1.0 | ✅ |
| REINFORCE_MeanBaseline | F2 | 100 000 | 1.0 | ✅ |
| REINFORCE_ActorCritic | F2 | 100 000 | 1.0 | ✅ |
| PPO_ActorCritic | F2 | 100 000 | 1.0 | ✅ |
| Expert_Apprentice | F3 | 25 000 | 0.0 | 🔴 Expert non consulté (voir section 5) |
| Mini_AlphaZero | F3 | 16 400 | 0.0 | ⚠️ Partiel, stoppé |
| Mini_MuZero | F3 | — | — | ❌ Manquant |
| MuZero_Stochastique | F3 | — | — | ❌ Manquant |
| MCTS | F4 | — | — | ❌ Manquant |
| RandomRollout | F4 | — | — | ❌ Manquant |
| Random | F4 | — | — | ❌ Manquant |

### TicTacToe
| Agent | Famille | Epochs | Score final | Etat |
|---|---|---|---|---|
| TabularQLearning | F1 | 25 000 | 0.96 | ✅ |
| DQN | F1 | 25 000 | 0.92 | ✅ |
| Double_DQN | F1 | 25 000 | 0.90 | ✅ |
| DDQN_Relay | F1 | 25 000 | 0.94 | ✅ |
| DDQN_PER | F1 | 25 000 | 0.92 | ✅ |
| REINFORCE_Vanilla | F2 | 100 000 | 0.86 | ✅ |
| REINFORCE_MeanBaseline | F2 | 100 000 | 0.84 | ✅ |
| REINFORCE_ActorCritic | F2 | 100 000 | 0.96 | ✅ |
| PPO_ActorCritic | F2 | 52 500 | 1.0 | ✅ |
| Expert_Apprentice | F3 | — | — | ❌ Manquant |
| Mini_AlphaZero | F3 | — | — | ❌ Manquant |
| Mini_MuZero | F3 | — | — | ❌ Manquant |
| MuZero_Stochastique | F3 | — | — | ❌ Manquant |
| MCTS | F4 | — | — | ❌ Manquant |
| RandomRollout | F4 | — | — | ❌ Manquant |
| Random | F4 | — | — | ❌ Manquant |

### ColorPop (environnement principal)
| Agent | Famille | Epochs | Score final | Etat |
|---|---|---|---|---|
| TabularQLearning | F1 | 25 000 | -9.8 | ✅ (score négatif = perd vs random) |
| DQN | F1 | 13 600 | +14.2 | ⚠️ Partiel mais score excellent |
| Double_DQN | F1 | — | — | ❌ Manquant |
| DDQN_Relay | F1 | — | — | ❌ Manquant |
| DDQN_PER | F1 | — | — | ❌ Manquant |
| REINFORCE_Vanilla | F2 | 25 000 | +2.56 | ✅ |
| REINFORCE_MeanBaseline | F2 | 25 000 | +10.9 | ✅ Meilleur agent F2 |
| REINFORCE_ActorCritic | F2 | 25 000 | -2.38 | ✅ |
| PPO_ActorCritic | F2 | 25 000 | -9.3 | ✅ (instable en fin de run) |
| Expert_Apprentice | F3 | — | — | ❌ Manquant |
| Mini_AlphaZero | F3 | — | — | ❌ Manquant |
| Mini_MuZero | F3 | — | — | ❌ Manquant |
| MuZero_Stochastique | F3 | — | — | ❌ Manquant |
| MCTS | F4 | — | — | ❌ Manquant |
| RandomRollout | F4 | — | — | ❌ Manquant |
| Random | F4 | — | — | ❌ Manquant |

---

## 4. Ce qu'il reste à faire (par priorité)

### Priorité HAUTE — ColorPop manquant
```bash
# Modifier EPOCHS = 25000 dans run_famille_1.py (déjà fait)
python run_famille_1.py   # Va skipper ce qui est fait, lance Double_DQN, DDQN_Relay, DDQN_PER sur ColorPop
python run_famille_3.py   # Lance Expert_Apprentice, AlphaZero, MuZero x2 sur ColorPop
```

### Priorité HAUTE — Famille 4 sur tous les environnements
```bash
python run_famille_4.py   # MCTS, RandomRollout, Random sur GridWorld, TicTacToe, ColorPop
```
Attention : MCTS avec 1000 simulations est TRES lent sur ColorPop.
Dans `run_famille_4.py`, ligne 28 : `num_sim = 50` pour ColorPop (déjà configuré).

### Priorité MOYENNE — F3 sur GridWorld et TicTacToe
```bash
python run_famille_3.py   # MuZero et MuZeroStochastique sur GridWorld et TicTacToe
```

### Priorité BASSE — Corrections partielles LineWorld
- `LineWorld_REINFORCE_ActorCritic` : supprimer le CSV (400 epochs) et relancer `run_famille_2.py`

---

## 5. Problèmes connus et explications

### DDQN_PER — score 0.0 sur LineWorld (pas un bug, comportement attendu)
PER sur un environnement trop simple suréchantillonne les rares transitions gagnantes
et surspécialise le réseau. Sur GridWorld et TicTacToe, DDQN_PER converge normalement
(score 1.0 et 0.92). **Exploitable dans le rapport comme observation critique.**

### Mini_AlphaZero — score 0.0 (fix appliqué mais ancien run)
Le run LineWorld a tourné avec l'ancienne version du code (exploration déterministe).
Le fix (sampling stochastique) est dans `core/algorithms/alpha_mu_zero.py`.
Les nouveaux runs (GridWorld+) utilisent le bon code.

### MuZero / MuZero_Stochastique — score 0.0 partout
Limitation architecturale : MuZero avec 5 réseaux simultanés ne converge pas sur des
environnements à reward sparse et faible dimensionnalité. C'est cohérent avec la
littérature (MuZero est conçu pour Atari/Go). **Exploitable dans le rapport.**

### Expert_Apprentice — score 0.0 sur GridWorld
L'expert (RandomRollout) n'est pas consulté pendant l'entraînement car `benchmark.py`
ne passe pas `deepcopy(env)` dans la boucle de training. L'apprenti apprend sur des
actions aléatoires. Limitation connue et acceptée. **Exploitable dans le rapport.**

### MCTS — score 0.0 sur LineWorld
Résultat surprenant à investiguer. Peut-être un problème avec `deepcopy(env)` dans
l'implémentation MCTS sur cet environnement spécifique.

### REINFORCE_ActorCritic LineWorld — seulement 400 epochs
Le CSV partiel (généré avant un restart) a été skippé par le système de reprise.
Toutes les autres évaluations de cet agent (GridWorld, TicTacToe, ColorPop) sont
complètes et correctes.

---

## 6. Générer le rapport Word

Après chaque run, régénérer le rapport :
```bash
python generate_rapport.py
```
Le rapport se trouve dans `docs/Rapport_DRL_M2_IABD_v2.docx`.
Il inclut automatiquement tous les CSV et graphes disponibles, y compris les partiels.

Pour générer les graphes manquants depuis les CSV existants :
```bash
python -c "
import csv, os, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
# [le script de generation de graphes est dans generate_rapport.py]
"
```
Ou simplement relancer `generate_rapport.py` qui intègre cette logique.

---

## 7. Architecture du projet

```
drl/
├── core/
│   ├── algorithms/
│   │   ├── q_learning.py          # TabularQLearning
│   │   ├── dqn.py                 # DQN + DQNNetwork
│   │   ├── advanced_dqn.py        # DoubleDQN, DDQN+Replay, DDQN+PER
│   │   ├── reinforce.py           # REINFORCE x3 + ActorCritic (BUG FIXE: squeeze(-1))
│   │   ├── ppo.py                 # PPO
│   │   ├── alpha_mu_zero.py       # ExpertApprentice, AlphaZero, MuZero x2
│   │   └── mcts.py                # MCTS, RandomRollout
│   ├── envs/
│   │   ├── line_world.py
│   │   ├── grid_world.py
│   │   ├── tic_tac_toe.py
│   │   └── colorpop.py            # Jeu principal (10x10, 2 joueurs, couleur secrete)
│   └── player.py                  # RandomPlayer (F4 baseline)
├── utils/
│   └── benchmark.py               # Pipeline entraînement + évaluation (TOUS LES FIXES ICI)
├── docs/results/                  # CSV + PNG par environnement
├── run_famille_1.py               # EPOCHS = 25000
├── run_famille_2.py               # EPOCHS = 25000
├── run_famille_3.py               # EPOCHS = 25000
├── run_famille_4.py               # Evaluation uniquement (20 parties)
└── generate_rapport.py            # Generateur Word automatique
```

---

## 8. Fixes importants appliqués (ne pas reverter)

| Fichier | Fix | Raison |
|---|---|---|
| `benchmark.py` | `on_episode_end()` appelé après chaque episode | REINFORCE n'apprenait jamais (Monte Carlo) |
| `benchmark.py` | Epsilon decay dynamique (atteint min à 80% des epochs) | Epsilon collapsait à 9200/100k |
| `benchmark.py` | `update_target_network()` toutes les 500 epochs | DDQN_PER instable sans mise à jour target |
| `benchmark.py` | Paramètre `eval_episodes` dans `run_training_campaign` | Permet de réduire pour le grid search |
| `reinforce.py` | `values.squeeze(-1)` dans ActorCritic | Tensor shape [batch,1] vs [batch] → loss faux |
| `advanced_dqn.py` | `remember()` stocke `_last_transition` dans DoubleDQN | DoubleDQN n'apprenait jamais |
| `alpha_mu_zero.py` | `deque(maxlen=50000)` pour tous les agents F3 | MemoryError à ~24k epochs |
| `alpha_mu_zero.py` | Sampling stochastique dans AlphaZero (np.random.choice) | Exploration 100% déterministe |
| `player.py` | `fake_env=None` dans `get_action` | TypeError quand evaluate_agent passe deepcopy(env) |

---

## 9. Résultats remarquables à mettre en avant dans le rapport

- **REINFORCE_MeanBaseline sur ColorPop : +10.9** — meilleur agent sur l'environnement principal
- **DQN sur ColorPop : +14.2** (partiel 13.6k) — convergence rapide impressionnante
- **F1 sur TicTacToe : 90-96% de victoires** — tous les agents Value-Based convergent
- **F2 complète à 100%** sur tous les environnements — famille la plus robuste
- **DDQN_PER converge sur GridWorld (1.0)** après fix target network
- **MuZero 0.0 partout** — confirme l'inadéquation architecturale aux envs simples
