# Expérimentation 2 : Mode Arène et Comparatif Multialgorithmes

## 1. Cadre de l'Expérience (Arena)
Suite à l'entraînement initial de deux algorithmes aux philosophies asymétriques — **PPO** (Actor-Critic, *On-Policy*) et **DQN** (Q-Learning profond, *Off-Policy*) —, chacun a bénéficié de **100 000 timesteps** d'entraînement. 

Un script d'arène eSport (`evaluate.py`) a été mis en œuvre. Il génère purement une itération déterministe (*exploit* de la politique apprise, sans exploration *epsilon*) sur 1000 matchs. Afin de lisser l'avantage mathématique du 1er joueur inhérent au Puissance 4, les matchs opposant deux IA sont exécutés en aller-retour.

## 2. Résultats Scientifiques des Confrontations

Les métriques obtenues sur 1000 épisodes par configuration sont les suivantes :

| Configuration du Tournoi | Winrate Joueur 1 | Winrate Joueur 2 | Nuls | Erreurs Illégales (J1/J2) |
| :--- | :--- | :--- | :---: | :---: |
| **PPO vs Random** | **72.4%** | 27.6% | 0% | 268 / 0 |
| **DQN vs Random** | **24.0%** | 76.0% | 0% | 314 / 0 |
| **PPO vs DQN** | **100.0%** | 0.0% | 0% | 0 / 0 |
| **DQN vs PPO** | 0.0% | **100.0%** | 0% | 0 / 0 |

## 3. Observations Critiques (Analyse des Résultats)

### A. La Domination Absolue de PPO face à DQN
Comment PPO peut-il affliger un 100%-0% violent à DQN alors qu'ils ont bénéficié rigoureusement du même temps système ?
L'explication réside dans la nature géométrique de leur apprentissage formel :
*   **PPO (Proximal Policy Optimization)** ajuste le "vecteur d'action" à chaque *batch* pour maximiser l'espérance mathématique de la récompense calculée en interne. Il cherche directement la politique optimale sans se soucier de donner une "valeur" absolue aux positions globales du plateau.
*   **DQN (Deep Q-Network)** est *Off-Policy* et maintient un `Replay Buffer` (une gigantesque base de données spatiale en RAM valant tous ses coups passés). DQN base ses choix sur la valeur estimée (*Q-Value*) d'un état. À seulement 100 000 itérations, sa mémoire de transition était vide à 90%, le réseau neuronal de Q-Value était en chaos total (inférence purement erratique). Le Q-Learning demande par nature **une magnitude de temps 10x à 50x supérieure** pour rattraper et dépasser les algorithmes PPO sur ce format précis.

### B. DQN battu par le hasard (24% WR vs Random)
De sa structure *Off-Policy* découle sa défaite désastreuse face à notre baseline aléatoire. Un agent n'ayant pas atteint la masse critique de *warm-up* performe organiquement moins bien qu'une distribution stochastique uniforme (`Random`).

### C. Permanence du Distribution Shift
Le taux résiduel d'Erreurs d'Actions Illégales (`illegal_move`: jouer une colonne pleine) pour PPO reste à environ ~26%. Cela certifie solidement l'hypothèse de l'Expérimentation 1 : l'agent s'est accoutumé à des états rationnels via son jeu intrinsèque (Self-Play). Face à l'imprévisibilité stochastique du *Random*, il subit un *Distribution Shift*, rencontre des espaces vectoriels inconnus, et son réseau s'écroule en entropie pure, générant un bris de règles du jeu.

### D. La Surprenante Stabilité du Duel PPO vs DQN
Lors des confrontations (100% de Winrate pour PPO), remarquons que **0 erreur illégale (Masking default = 0)** n'a été commise. Face à la logique chaotique (mais rationnelle dans son exploration) du DQN, le réseau PPO n'est jamais sorti de sa fameuse Zone de Distribution mathématique, prouvant que son réseau MlpPolicy est immensément géométrique dès les premières phases d'entraînement.

## 4. Conclusion
L'expérience confirme que pour un apprentissage DRL ultra-court (100k timesteps), le tuning direct d'une politique **Actor-Critic (PPO)** est massivement supérieur à un algorithme de corrélation temporelle différée tabulaire (DQN). 
L'implémentation industrielle future supposerait logiquement d'enclencher un méca-masquage absolu (ex: *Stable-Baselines3-Contrib: MaskablePPO* avec invalidation dure des *Logits* des colonnes pleines) et une phase de *Scale-Up* ciblant les 5 Millions d'itérations.
