# L'Histoire du Projet : L'École des Gladiateurs Virtuels (Storytelling)

*Ce document a pour but de vous aider à visualiser l'architecture globale du projet de manière narrative. Utilisez cette analogie lors de votre soutenance pour captiver le jury et vulgariser les concepts complexes.*

---

Imaginez que notre groupe de recherche a construit une école pour gladiateurs virtuels (nos Intelligences Artificielles). L'objectif est de trouver la méthode d'entraînement la plus efficace pour créer le combattant ultime.

## 1. Les Arènes (Les 4 Environnements)

Avant d'envoyer nos gladiateurs affronter le boss final, nous devions nous assurer qu'ils savaient "marcher". Nous avons donc construit 4 arènes de difficulté croissante :

- **L'arène niveau 1 (Line World)** : Un simple couloir tout droit. L'IA doit juste apprendre à avancer sans tomber à gauche.
- **L'arène niveau 2 (Grid World)** : Un labyrinthe 2D. L'IA doit apprendre à s'orienter dans l'espace pour trouver la sortie.
- **L'arène niveau 3 (Tic-Tac-Toe / Morpion)** : Le premier adversaire. L'IA doit apprendre à se battre contre quelqu'un d'autre dans un jeu à "somme nulle" (si je gagne, tu perds).
- **L'arène Boss Final (ColorPop)** : Un enfer combinatoire en 10x10 avec de la gravité et des couleurs secrètes. L'espace des possibles est plus grand que le nombre d'atomes dans l'univers. Seuls les gladiateurs les plus intelligents peuvent y survivre.

## 2. Les Cerveaux (Les 16 Agents)

Nous avions 16 cerveaux "vides". Notre objectif scientifique était de tester **4 méthodes d'apprentissage fondamentalement différentes** pour voir laquelle crée le meilleur gladiateur sur ColorPop.

### A. Les "Calculateurs Bruts" (Famille Heuristique : MCTS, RandomRollout)
Eux n'apprennent jamais de leurs erreurs passées. Mais avant de frapper, ils s'arrêtent, imaginent 1000 combats différents dans leur tête en une fraction de seconde, et choisissent le coup qui a rapporté le plus de victoires dans leur imagination. C'est lent, mais redoutablement fort.

### B. Les "Comptables" (Famille Value-Based : DQN, Replay Buffer)
Eux apprennent en mettant un "prix" sur chaque situation. S'ils voient un alignement de 3 couleurs, leur cerveau clignote et dit *"Ceci vaut 100 points"*. Pour éviter qu'ils ne deviennent amnésiques à force d'apprendre de nouvelles choses, on leur a greffé un disque dur (**Experience Replay**). La nuit, ils "rêvent" de leurs anciens combats piochés au hasard pour ne jamais oublier leurs erreurs passées.

### C. Les "Instinctifs" (Famille Policy-Based : REINFORCE, PPO)
Eux ne calculent pas de prix. Ils jouent à l'instinct ("J'ai 80% de chances que casser ce bloc bleu soit la meilleure stratégie"). Si à la fin de la partie ils ont gagné, ils se disent *"Super, je ferai plus souvent ce que je viens de faire"*. **PPO** est le meilleur d'entre eux (c'est le cerveau qui propulse ChatGPT) car il s'interdit de changer d'instinct trop brusquement, ce qui lui permet d'évoluer avec une stabilité parfaite.

### D. Les "Génies Hallucinés" (Famille GAFAM : AlphaZero, MuZero)
C'est l'élite absolue. L'agent **MuZero** n'a même pas besoin qu'on lui donne les règles du jeu ColorPop. Il possède un réseau de neurones qui *"compresse"* la réalité. Il rêve d'un monde abstrait (l'Espace Latent), il y simule des combats virtuels, et trouve le chemin de la victoire dans ce monde de rêve avant de l'appliquer dans le monde réel. C'est de la magie noire mathématique.

## 3. Le Diplôme (Le Benchmark et les Métriques)

À la fin de l'apprentissage, nous avons fait passer l'examen final à nos 16 gladiateurs. Nous les avons tous lâchés dans l'arène ColorPop, contre un adversaire chaotique (le Random Agent). 

Nous avons mesuré la vitesse de leur cerveau (Temps de réflexion par coup), leur agilité (Longueur de la partie) et leur force pure (Score brut). 

Toutes ces données ont été extraites dans des fichiers CSV grâce à notre **Usine à Benchmarks** automatisée. C'est grâce à ces données brutes que nous pouvons nous présenter devant le jury et affirmer scientifiquement : 

> *"Nous avons prouvé que le gladiateur MuZero est structurellement le plus puissant, que les Comptables (DQN) ont un besoin absolu de leur disque dur pour survivre, et que les Instinctifs (PPO) nécessitent beaucoup plus d'entraînement pour converger."*
