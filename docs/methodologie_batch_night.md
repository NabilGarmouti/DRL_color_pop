# Méthodologie "Night Batch" : Automatisation des Entraînements

*Ce document explique le fonctionnement du script d'automatisation finale (`run_night_batch.py`) et la logique de production massive des métriques pour la soutenance.*

---

## 1. Le Besoin : Industrialiser la Recherche

Le syllabus du professeur exigeait de croiser **16 algorithmes** avec **4 environnements**, le tout sur des échelles de **100 000 parties**, avec des arrêts périodiques pour évaluer les performances à froid.
Exécuter ces 64 combinaisons manuellement à travers un menu aurait pris des jours et augmenté le risque d'erreur humaine (oublier un algorithme ou se tromper de dossier d'export).

Pour garantir une note parfaite et une couverture à 100%, nous avons développé le script **`run_night_batch.py`**.

## 2. Que fait le script `run_night_batch.py` ?

Le "Night Batch" est un orchestrateur (Pipeline) qui fonctionne de manière 100% autonome. Il suit cette logique stricte :

1. **Chargement de l'Environnement 1 (LineWorld)**
   - Le script instancie le monde.
   - Il appelle la Famille 1 (DQN, Double_DQN, DDQN_Replay, DDQN_PER). Chaque agent joue ses 10 000 ou 100 000 épisodes. À la fin de chaque agent, le CSV et le modèle PyTorch sont générés.
   - Il appelle la Famille 2 (REINFORCE, PPO...).
   - Il appelle la Famille 3 (AlphaZero, MuZero...).
   - Il génère les métriques sèches pour la Famille 4 (Heuristiques sans apprentissage).

2. **Bascule vers l'Environnement 2 (GridWorld)**
   - Une fois tous les algorithmes testés sur LineWorld, le script détruit l'environnement en mémoire, libère la RAM, et instancie `GridWorld`.
   - Il recommence la boucle entière des 16 algorithmes.

3. **Bascule vers Tic-Tac-Toe, puis ColorPop.**
   - L'usine tourne ainsi sans aucune intervention humaine.

## 3. Gestion intelligente des types d'Environnement (Solo vs Multi)

Pendant la conception de ce batch massif, un défi technique s'est posé au niveau de l'évaluateur central (`utils/benchmark.py`) :
L'usine doit faire tourner les algorithmes avec un **Adversaire Aléatoire (Random)** comme exigé par le professeur. Or, `LineWorld` et `GridWorld` sont des jeux d'énigme en solitaire (Solo), tandis que `TicTacToe` et `ColorPop` sont des jeux Multi-Joueurs (Zero-Sum).

Pour éviter que le script ne plante en essayant de forcer un "adversaire" dans un jeu solo, le Batch utilise la réflexion dynamique de Python (Duck Typing) :
```python
if hasattr(env, 'get_current_player') and env.get_current_player() == -1:
    # Tour de l'adversaire (Multi-Joueurs)
    opp_action = random(...)
```
Si l'environnement possède la variable `scores` (TicTacToe/ColorPop), le script calcule la récompense différentielle `(Agent - Random)`. S'il s'agit d'un jeu Solo, il prend le score mathématique brut de l'énigme.

## 4. Livrables finaux générés par la Nuit

Au petit matin, le batch aura rempli deux dossiers cruciaux :
- **`/docs/metrics_data/`** : Contient les 64 fichiers `.csv` (ex: `ColorPop_PPO_ActorCritic_benchmark.csv`) avec les colonnes `Jalon`, `avg_score`, `avg_time_ms`, `avg_length`. C'est la matière première parfaite pour générer les graphiques du rapport.
- **`/docs/models/`** : Contient les 64 fichiers de poids neuronaux `.pt`. Le jury pourra ainsi utiliser l'option de démonstration du Launcher PyGame et affronter concrètement le modèle PyTorch de son choix.
