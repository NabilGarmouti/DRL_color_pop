import json
import matplotlib.pyplot as plt
import os
import numpy as np

def smooth_curve(points, factor=0.9):
    smoothed = []
    for point in points:
        if smoothed:
            previous = smoothed[-1]
            smoothed.append(previous * factor + point * (1 - factor))
        else:
            smoothed.append(point)
    return smoothed

def generate_graph(file_name, title, y_label):
    path = f"docs/metrics_data/{file_name}.json"
    if not os.path.exists(path):
        print(f"Fichier de métrique introuvable : {path}")
        return
        
    with open(path, "r") as f:
        data = json.load(f)
        
    smoothed = smooth_curve(data, factor=0.95)
    
    plt.figure(figsize=(10, 6))
    plt.plot(data, alpha=0.3, color='steelblue', label='Valeur Brute')
    plt.plot(smoothed, color='darkred', linewidth=2, label='Moyenne Lissée (EMA)')
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Épisodes (Parties Complètes)', fontsize=12)
    plt.ylabel(y_label, fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    
    save_path = f"docs/metrics_data/{file_name}_graph.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Graphique généré : {save_path}")

if __name__ == "__main__":
    print(">>> Génération des Courbes d'Évaluation (Matplotlib)...")
    generate_graph("LineWorld_qlearning", "Phase 3: Q-Learning Tabulaire (LineWorld 1D)", "Récompense Cumulée")
    generate_graph("GridWorld_qlearning", "Phase 3: Q-Learning Tabulaire (GridWorld 5x5)", "Récompense Cumulée")
    generate_graph("TicTacToe_qlearning", "Phase 3: Q-Learning (Morpion Self-Play)", "Récompense Cumulée")
    generate_graph("colorpop_dqn_scores", "Phase 3: Déploiement Deep Q-Network (ColorPop Multi)", "Score Brute de Destruction")
    generate_graph("colorpop_ppo_scores", "Phase 3: Déploiement Proximal Policy Optimization (PPO ColorPop)", "Score Brute de Destruction")
