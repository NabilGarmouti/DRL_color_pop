# Architecture Avancée : Moteur d'Apprentissage & POMDP

*Ce document compile les choix architecturaux majeurs qui ont été faits sur le projet pour répondre aux exigences du professeur et pour résoudre les problèmes d'I.A liés à l'environnement ColorPop.*

---

## 1. Paradigme d'Entraînement : Self-Play VS Aléatoire

### L'approche initiale : Le Self-Play absolu
Au départ, l'architecture d'entraînement de nos agents (dans `utils/benchmark.py`) était basée sur le **Self-Play**. 
L'environnement demandait une action, notre réseau de neurones (ex: PPO) choisissait le coup, puis l'environnement inversait le plateau pour passer au Joueur 2. Le script demandait alors **au même réseau de neurones** de jouer pour le Joueur 2. 
* L'I.A. jouait aux échecs contre elle-même.
* C'est la méthode de pointe utilisée par Google DeepMind (AlphaZero), mais elle posait un problème académique : le professeur avait explicitement demandé un entraînement *« contre un Random d'abord »*.

### L'approche finale : Agent vs Random
Pour coller parfaitement au syllabus, la boucle d'entraînement a été réécrite :
1. **L'Agent joue (Joueur 1)** : Le réseau de neurones choisit son coup.
2. **L'Adversaire joue (Joueur 2)** : Le script prend le relais et pioche un coup **strictement aléatoire** (`np.random.choice`).
3. **Le Round d'apprentissage** : Au lieu d'apprendre coup par coup, notre Agent considère que son action englobe sa propre décision *ET* la réaction de l'adversaire. La récompense que l'I.A. reçoit est calculée ainsi :
   > `Récompense Nette = (Points marqués par l'I.A) - (Points marqués par le joueur Random)`

Grâce à cette formule mathématique, l'I.A. n'apprend pas seulement à faire des points pour elle-même. Elle apprend la **stratégie défensive** : bloquer les opportunités pour éviter que l'adversaire aléatoire ne marque des points (ce qui ferait baisser la récompense globale de l'Agent).

---

## 2. ColorPop : Le défi de l'Observabilité Partielle (POMDP)

ColorPop n'est pas un jeu de puzzle classique, c'est un jeu Multi-Joueurs avec des règles très sadiques :
1. Chaque joueur se voit assigner une **couleur secrète**.
2. Il ne connaît pas la couleur de son adversaire.
3. Il marque des points **uniquement** lorsqu'il détruit un bloc de sa propre couleur.
4. S'il détruit un bloc de la couleur de l'adversaire, les points vont à l'adversaire !

### Le problème de l'aveuglement
Dans un premier temps, la fonction `encode_state` de `ColorPopEnv` (qui est la caméra à travers laquelle l'I.A. observe le jeu) ne renvoyait qu'une grille de 100 cases (10x10). 
L'I.A. observait le terrain, mais **elle ne connaissait pas sa propre couleur secrète**. 
Le problème mathématique devenait un **POMDP** *(Partially Observable Markov Decision Process)* : l'information nécessaire pour gagner n'était pas présente dans l'observation. L'I.A. jouait "à l'aveugle", espérant avoir de la chance.

### La solution : Injection de l'Objectif Latent
Pour régler ce problème critique soulevé lors de l'audit de l'environnement, le code a été modifié :
- La taille de l'état (State Size) est passée de `100` à `101`.
- La fonction `encode_state` de l'environnement ColorPop concatène désormais les 100 cases du plateau avec **1 information supplémentaire** : l'ID mathématique de la couleur secrète du joueur courant (`self.secret_colors[self.current_player] / self.num_colors`).

Grâce à cet ajout, le réseau de neurones reçoit le plateau *et sa directive*. L'I.A. "sait" enfin qu'elle est l'équipe Rouge ou Bleue. Elle peut donc activement chasser sa couleur et ignorer le reste, décuplant ainsi son intelligence stratégique sans risquer de faire gagner des points à l'adversaire.
