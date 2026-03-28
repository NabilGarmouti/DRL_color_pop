# Spécifications de l'Environnement Connect Four DRL

## 1. Introduction
Ce document détaille la formalisation du jeu "Puissance 4" (Connect Four) en tant qu'environnement compatible avec les méthodes de Deep Reinforcement Learning (DRL). Il répond aux critères de modélisation du Processus de Décision Markovien (MDP).

## 2. Espace d'État (State Space)
L'état (observation) du jeu est renvoyé sous la forme d'un tenseur de forme vectorielle.

*   **Format** : Tenseur 2D de forme `(6, 7)` représentant les 6 lignes et 7 colonnes.
*   **Type de données** : `np.int8`
*   **Encodage (État Canonique)** : L'observation retournée par une itération `step(action)` est toujours calculée *du point de vue du joueur à qui c'est le tour de jouer*.
    *   `1` : Pions du joueur actuel.
    *   `-1` : Pions du joueur adverse.
    *   `0` : Cases vides.

**Exemple d'intuition :**
À la fin du tour du Joueur 1, le monde "s'inverse" (multiplication par -1) pour le Joueur 2. De ce fait, un réseau de neurones n'a pas besoin de savoir s'il est "Rouge" ou "Jaune" ; il cherchera toujours à aligner ses propres jetons à lui (les `1`) et bloquer l'ennemi (les `-1`).

## 3. Espace d'Actions (Action Space)
L'interaction de l'agent se fait via un choix de colonne.

*   **Format** : Espace discret à 7 dimensions (`Discrete(7)`). L'action est un entier $a \in [0, 6]$.
*   **Action Masking (Légalité des actions)** : 
    *   Si la dernière ligne (ligne du haut, index 0) d'une colonne est libre, l'action pour cette colonne est légale.
    *   L'environnement fournit après chaque itération un dictionnaire `info` incluant `info['legal_actions']` ou un masque (ex : `[True, False, ...]`) pour empêcher l'agent DRL de tenter de jouer dans une colonne pleine. C'est l'un des "pièges classiques" du RL évité grâce à cette mécanique.

## 4. Dynamique des Règles et Conditions Terminales
Le jeu est tour par tour, séquentiel et déterministe. Les pions subissent la gravité (ils "tombent" à la coordonnée la plus basse disponible de la colonne sélectionnée).

*   **Condition Terminale 1 (Victoire)** : Un acteur a réussi à aligner 4 de ses pions, horizontalement, verticalement ou diagonalement.
*   **Condition Terminale 2 (Égalité)** : Plus aucune action légale n'est possible (grille de 42 cases pleine) et aucun alignement gagnant n'est constaté.

## 5. Fonction de Récompense (Reward Shaping)
Pour le cadre de notre projet de base, la fonction de récompense est éparse (sparse reward) :

*   **Victoire** : Si l'action $a_t$ a mené à l'alignement de 4 jetons, la récompense perçue par l'agent est de $+1$.
*   **Défaite** : Le jeu étant tour par tour, si l'agent gagne au $t$, cela signifie que l'agent précédent a perdu au pas $t-1$. Bien que hors du cadre initial si l'on joue contre un agent Random, en cas de jeu Auto-Play (self-play), l'adversaire recevra un log de récompense de $-1$.
*   **Partie et Nul** : La récompense est à $0$ pendant le déroulement du jeu, et $0$ en cas de match nul (plateau de jeu rempli).
*   *Note sur d'éventuels développements futurs* : En cas de tentative d'action illégale (sans masking), le jeu rendra instantanément une condition `done=True` et fournira une récompense fortement négative (ex: $-10$) afin d'apprendre rapidement les règles. Dans notre implémentation de base, cela lévera simplement une *Exception* en mode simulation.

## 6. Architecture Technique et Compatibilité Gymnasium
L'architecture Python respectera les codes de l'API standard *OpenAI Gymnasium / Farama*.
*   On y retrouvera principalement `reset()` et `step()`.
*   Le jeu retournera un tuple `(state, reward, done, info)`.
