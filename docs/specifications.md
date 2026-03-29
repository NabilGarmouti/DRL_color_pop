# Documents de Spécifications (Vecteurs d'Encoding)

Ce document décrit très exactement à quoi ressemble le vecteur d'input (l'État "vus" par les yeux du modèle IA) fourni au réseau de neurones, ainsi que le vecteur d'output (l'Action) généré par ce dernier, pour chaque environnement développé dans ce projet.

---

## 1. LineWorld (Environnement de Test 1D)
- **Vecteur d'État (Input / Encoding State) :** La position de l'agent est encodée comme un simple scalaire entier (espace `Discrete`) indiquant son index actuel sur la ligne.
  - *Exemple visuel : `[2]` (L'agent se trouve sur la 3ème case de la ligne).*
- **Vecteur d'Action (Output / Encoding Action) :** Le réseau génère un vecteur d'output de taille 2 représentant deux neurones de choix discrets : la volonté de se déplacer à Gauche (`0`) ou à Droite (`1`).

---

## 2. GridWorld (Environnement de Test 2D)
- **Vecteur d'État (Input / Encoding State) :** L'état est l'encodage spatial brut de la position absolue de l'agent fourni sous forme d'un tenseur 1D (espace `MultiDiscrete`) contenant deux entiers cartésiens. 
  - *Exemple visuel : `[0, 3]` (L'agent est sur la Ligne 0, Colonne 3 de la matrice).*
- **Vecteur d'Action (Output / Encoding Action) :** Le réseau produit un vecteur discret probabiliste de taille 4, liant chaque index à l'une des 4 directions cardinales : Haut, Bas, Gauche, Droite.

---

## 3. Tic-Tac-Toe (Environnement de Test Multi-Agents)
- **Vecteur d'État (Input / Encoding State) :** Le réseau reçoit une matrice 2D `3x3` signée (espace `Box[-1, 1]`), préalablement inversée dynamiquement à chaque tour de manière **canonique** (le réseau lit donc systématiquement 1 = Ses pions, 0 = Lignes vides, -1 = Pions adverses, peu importe son tour de jeu formel).
  - *Exemple d'input au début du réseau : `[[1, -1, 0], [0, 1, 0], [-1, 0, 0]]`*
- **Vecteur d'Action (Output / Encoding Action) :** Le réseau sort un vecteur aplati ("flatten") continu d'une dimension de taille 9. L'index choisi parmi ces 9 possibilités correspondra à un ciblage sur la grille 3x3 lue de gauche à droite, de haut en bas (index 0 pour `[0,0]` jusqu'à 8 pour `[2,2]`).

---

## 4. ColorPop Solo (Le Jeu Principal)
- **Vecteur d'État (Input / Encoding State) :** L'agent reçoit l'état organique complet du jeu sous la forme d'une énorme matrice bidimensionnelle (par exemple de dimension `10x10`), où l'état de chaque neurone d'entrée est un simple entier codant le canal numérique (0 à 5) de sa couleur, structure optimisée pour être reconnue par des filtres de modèles CNN visuels.
- **Vecteur d'Action (Output / Encoding Action) :** L'output neuronal global englobe autant de probabilités d'actions qu'il y a de cellules dans la matrice complète de ColorPop (espace `Discrete(100)` par exemple). L'index dominant (ex: 34) décidé par le réseau sera mathématiquement re-traduit en coordonnées matricielles par notre moteur physique `(y, x)` via les quotients et restes modulo de la grille. Les outputs du bot menant à des actions brisant les règles du moteur métier provoqueront une pénalité instantanée de Reward Shaping (-10.0 Pts).
