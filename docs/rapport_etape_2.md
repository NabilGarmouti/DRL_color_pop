# 📄 Rapport d'Étape 2 : Refonte Architecturale & Mode Multi-Agents

**Projet** : Deep Reinforcement Learning - DRL ColorPop
**Date de révision** : Post-Soutenance (Phase 2)
**Objectif** : Application stricte des correctifs exigés par le jury et transition vers une architecture logicielle "From-Scratch" de qualité industrielle pour l’I.A. multijoueur.

---

## 1. Création d'un Contrat d'Environnement (Abandon de Gymnasium)

Suite aux recommandations d'éviter l'usage intensif de surcouches externes comme `Gymnasium`, l'architecture du projet a été intégralement extraite de ses anciennes dépendances.

Nous avons écrit notre propre **Interface Abstraite (Contrat Maison)** dans `core/envs/base.py`. Ce contrat garantit le contrôle total du Grahal mathématique du projet :
- L'agent doit utiliser `env.get_available_actions()` en lieu et place d'un Sampling probabiliste non-borné.
- Les signatures ont été optimisées en retirant le flag Gym de `truncated` au profit d'un T-Tuple plus basique : `(Nouvel État, Récompense, Done, Infos)`.

## 2. Ajustements Techniques des Environnements de Test (Sanity Checks)

Les 3 environnements de tests ont été corrigés selon le cahier des charges :
1. **LineWorld (1D)** : Le point de départ automatique a été déplacé strictement au milieu de la ligne mathématique.
2. **GridWorld (2D)** : La taille classique a été normalisée à une grille stricte de `5x5`.
3. **Refonte des Pénalités (Legal Masking)** : Avant, une action erronée ou illégale infligeait de lourdes pénalités arbitraires (ex: -10). Cette méthode, bien que standardisée en Reward Shaping, a été remplacée par un blocage brutal : **L'action illégale n'est désormais tout simplement pas exécutée ni pénalisée par le moteur de transition**, le jeu forçant le Masquage via l'algorithme "Legal Action" afin d'accélérer l'apprentissage en limitant l'arbre d'exploration du Q-Network.

## 3. Évolution vers le Tenseur Numérique (Feature Encoding)

La future Intelligence Artificielle (Zero-Sum, Actor-Critic, ou PPO) manipulera des tenseurs. Nous avons ajouté un système d'encoding de l'état absent dans la Phase 1. 

La méthode `encode_state()` retourne dorénavant la topologie du jeu aplatie sous la forme d'un vecteur d'apprentissage (Feature Vector) à 1 dimension (Ex: `(25,)` pour le Grid 5x5, `(100,)` normalisés pour la Grille ColorPop), évitant la gestion ardue du visuel ou des données structurées pour le Réseau de Neurones.

## 4. Refonte du Moteur Principal (ColorPop Mutlijoueurs)

Le jeu **ColorPop**, originellement orienté vers un scoring "Solo" type Candy Crush, a été requalifié en arène compétitive multi-agents.

- **Le Shared Board Alternatif & Stratégie des Couleurs Secrètes** : Deux agents adverses (P1 vs P2) interagissent par système de tours sur la même grille. Mais l'innovation réside dans le système de *Couleurs Secrètes*. À chaque début de partie, chaque joueur se voit assigner une couleur objectif (invisible de son adversaire). Percer le groupe d'une certaine couleur ne fait grimper le score que du joueur auquel la couleur secrète appartient ! Ce modèle zero-sum ultra-stratégique ouvre la porte au bluff, et pousse les algorithmes à analyser le board pour deviner l'objectif ennemi. Le calcul terminal attribue `1.0` de victoire au joueur dominant la séance. 
- **La Règle de Lissage (5 cubes max)** : Nous avons développé un algorithme de contrainte visuelle et physique lors de l'initialisation du plateau. La méthode `_smooth_board` repère tous les groupes d'adjacence identiques comportant strictement plus de $5$ cubes et introduit au sein de ce groupe un bruit aléatoire coloré forcé, scindant l'amas en conformité avec la directive du Jury.

## 5. Augmentation Graphique des Outils de Mésures (UI)

Pour faciliter le suivi temporel et démontrer le déplacement concret d'une entité stochastique, tout le projet se dote désormais d'outils visuels fluides. 

Le nouveau sélecteur (`launcher.py`) ne renvoie plus d'ASCII lourd dans la console du terminal, mais instance dynamiquement des modules de surcouche **PyGame** pour LineWorld, GridWorld, TicTacToe, ainsi qu'une interface P1 vs IA en temps réel pour le ColorPop. 

Notre outil de benchmark CPU sans-GUI (`simulate_random.py`), quant à lui, demeure capable de tester numériquement et silencieusement 1000 configurations pour la rentabilité hardware.
