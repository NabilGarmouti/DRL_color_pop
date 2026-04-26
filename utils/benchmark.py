import time
import os
import csv
import copy
import numpy as np

def evaluate_agent(agent, env_class, env_kwargs, eval_episodes=50, is_heuristic=False):
    """
    Exécute l'agent en mode ÉVALUATION SÈCHE (Epsilon=0).
    Capture les 3 métriques obligatoires du syllabus : 
    - Score Moyen (taux de victoire ou différentiel)
    - Temps d'un coup (ms)
    - Longueur de la partie (steps)
    """
    scores = []
    move_times_ms = []
    game_lengths = []
    
    env = env_class(**env_kwargs)
    
    for ep in range(eval_episodes):
        if is_heuristic:
            # Affichage dynamique sur la même ligne
            print(f"   ... Partie Heuristique {ep+1}/{eval_episodes} en cours ...", end='\r', flush=True)
            
        env.reset()
        state = env.encode_state()
        done = False
        steps = 0
        cumulative_reward = 0.0
        
        while not done and steps < 500:
            legal = env.get_available_actions()
            if not legal: break
            
            t0 = time.time()
            if is_heuristic:
                action = agent.get_action(state, legal, copy.deepcopy(env))
            else:
                action = agent.get_action(state, legal, evaluate=True)
            t1 = time.time()
            move_times_ms.append((t1 - t0) * 1000.0)
            
            _, reward, done, _ = env.step(action)
            cumulative_reward += reward
            steps += 1
            
            if done: break
            
            # Tour de l'adversaire Random (SEULEMENT si multi-joueurs)
            if hasattr(env, 'get_current_player') and env.get_current_player() == -1:
                opp_legal = env.get_available_actions()
                if opp_legal:
                    opp_action = int(np.random.choice(opp_legal))
                    _, opp_reward, done, _ = env.step(opp_action)
                    steps += 1
                    # Si l'adversaire gagne, c'est une défaite pour notre agent
                    if done and opp_reward > 0:
                        cumulative_reward -= 1.0
                
            state = env.encode_state()
            
        # Score final selon le type d'environnement
        if hasattr(env, 'scores'):
            # ColorPop : différentiel de points
            final_score = float(env.scores[1] - env.scores[-1])
        else:
            # LineWorld/GridWorld : récompense cumulée (1.0 victoire, 0.0 timeout)
            # TicTacToe : 1.0 victoire, -1.0 défaite, 0.0 nul
            final_score = cumulative_reward
        
        scores.append(final_score)
        game_lengths.append(steps)
        
    return {
        "avg_score": round(float(np.mean(scores)), 4),
        "avg_time_ms": round(float(np.mean(move_times_ms)), 4) if move_times_ms else 0.0,
        "avg_length": round(float(np.mean(game_lengths)), 2)
    }

def run_training_campaign(agent_name, agent, env_class, env_kwargs, total_episodes=10000, env_name="", eval_episodes=50):
    """
    Le Laboratoire. Entraîne l'I.A et la met en pause aux Checkpoints pour extraire 
    les vraies performances pures (sans le bruit aléatoire de l'exploration apprentissage).
    """
    # Checkpoints dynamiques : tous les 100 epochs
    checkpoint_interval = 100
    checkpoints = set(range(checkpoint_interval, total_episodes + 1, checkpoint_interval))
    results = []
    
    # Structure de dossiers par environnement
    base_dir = f"docs/results/{env_name}" if env_name else "docs/results"
    metrics_dir = os.path.join(base_dir, "metrics")
    models_dir = os.path.join(base_dir, "models")
    graphs_dir = os.path.join(base_dir, "graphs")
    
    # [PATCH] Système de Reprise (Resume)
    csv_path = os.path.join(metrics_dir, f"{agent_name}_benchmark.csv")
    if os.path.exists(csv_path):
        print(f"⏭️  [RESUME] {agent_name} déjà entraîné (CSV trouvé). On passe au suivant !")
        return []
        
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(graphs_dir, exist_ok=True)
    
    env = env_class(**env_kwargs)
    
    print(f"\n🚀 Lancement Campagne : {agent_name} sur {total_episodes} parties.")
    
    # [FIX] Ajustement dynamique de l'epsilon_decay pour éviter une convergence prématurée
    # On veut que epsilon atteigne epsilon_min à environ 80% de l'entraînement
    if hasattr(agent, 'epsilon_decay') and hasattr(agent, 'epsilon_min'):
        import math
        target_epoch = int(total_episodes * 0.8)  # Epsilon atteint le minimum à 80%
        if target_epoch > 0:
            agent.epsilon_decay = math.exp(math.log(agent.epsilon_min / agent.epsilon) / target_epoch)
            print(f" ⚙️ Epsilon Decay auto-ajusté : {agent.epsilon_decay:.6f} (ε_min à ~{target_epoch} epochs)")
    
    # Évaluation Initiale (Random - Avant apprentissage)
    init_metrics = evaluate_agent(agent, env_class, env_kwargs, eval_episodes=eval_episodes)
    current_epsilon = getattr(agent, 'epsilon', 'N/A')
    results.append({"Jalon": 0, **init_metrics, "epsilon": current_epsilon})
    print(f" > Jalon 0 (Hasard) | Score: {init_metrics['avg_score']:.2f} | Tps/Coup: {init_metrics['avg_time_ms']:.2f}ms | Long: {init_metrics['avg_length']:.1f} | ε: {current_epsilon}")
    
    for ep in range(1, total_episodes + 1):
        env.reset()
        state = env.encode_state()
        done = False
        prev_diff = 0.0
        steps = 0
        
        while not done and steps < 500:
            legal = env.get_available_actions()
            if not legal: break
            
            action = agent.get_action(state, legal, evaluate=False)
            _, reward, done, _ = env.step(action)
            
            if done:
                next_state = env.encode_state()
                next_legal = env.get_available_actions()
                agent.remember(state, action, float(reward), next_state, done, next_legal)
                agent.train_step()
                break
                
            # Tour de l'adversaire aléatoire
            if hasattr(env, 'get_current_player') and env.get_current_player() == -1:
                opp_legal = env.get_available_actions()
                if opp_legal:
                    opp_action = int(np.random.choice(opp_legal))
                    _, _, done, _ = env.step(opp_action)
                    steps += 1
            
            next_state = env.encode_state()
            steps += 1
            
            # Calcul du reward d'apprentissage (Différentiel ou Standard)
            if hasattr(env, 'scores'):
                current_diff = env.scores[1] - env.scores[-1]
                agent_reward = float(current_diff - prev_diff)
                prev_diff = current_diff
            else:
                agent_reward = float(reward)
                
            next_legal = env.get_available_actions()
            agent.remember(state, action, agent_reward, next_state, done, next_legal)
            agent.train_step()
            state = next_state
            
        if hasattr(agent, "on_episode_end"):
            agent.on_episode_end()

        if hasattr(agent, "decay_epsilon"):
            agent.decay_epsilon()

        if ep % 500 == 0 and hasattr(agent, "update_target_network"):
            agent.update_target_network()
            
        # Checkpoint : évaluation et sauvegarde tous les 100 epochs
        if ep in checkpoints:
            metrics = evaluate_agent(agent, env_class, env_kwargs, eval_episodes=eval_episodes)
            current_epsilon = round(getattr(agent, 'epsilon', 0), 4) if isinstance(getattr(agent, 'epsilon', 'N/A'), float) else 'N/A'
            results.append({"Jalon": ep, **metrics, "epsilon": current_epsilon})
            print(f" > Époque {ep:>6}/{total_episodes} | Score: {metrics['avg_score']:.2f} | Tps: {metrics['avg_time_ms']:.2f}ms | Long: {metrics['avg_length']:.1f} | ε: {current_epsilon}")

            # Sauvegarde CSV à chaque checkpoint
            csv_path = os.path.join(metrics_dir, f"{agent_name}_benchmark.csv")
            with open(csv_path, mode='w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=["Jalon", "avg_score", "avg_time_ms", "avg_length", "epsilon"])
                writer.writeheader()
                writer.writerows(results)

    # Sauvegarde du Modèle Entraîné (Exigence Professeur)
    model_path = os.path.join(models_dir, f"{agent_name}_final.pt")
    try:
        import torch
        if hasattr(agent, "q_network"):
            torch.save(agent.q_network.state_dict(), model_path)
        elif hasattr(agent, "q_net"):
            torch.save(agent.q_net.state_dict(), model_path)
        elif hasattr(agent, "network"):
            torch.save(agent.network.state_dict(), model_path)
        elif hasattr(agent, "policy"):
            torch.save(agent.policy.state_dict(), model_path)
        elif hasattr(agent, "actor"):
            torch.save(agent.actor.state_dict(), model_path)
        elif hasattr(agent, "apprentice"):
            torch.save(agent.apprentice.state_dict(), model_path)
        elif hasattr(agent, "repr_net"):
            torch.save({
                'repr_net': agent.repr_net.state_dict(),
                'dyn_hidden': agent.dyn_hidden.state_dict(),
                'dyn_reward': agent.dyn_reward.state_dict(),
                'pred_policy': agent.pred_policy.state_dict(),
                'pred_value': agent.pred_value.state_dict()
            }, model_path)
    except Exception:
        pass

    # Génération du graphe de performance
    _generate_graph(results, agent_name, graphs_dir)

    csv_path = os.path.join(metrics_dir, f"{agent_name}_benchmark.csv")
    print(f"✅ {agent_name} terminé → {csv_path}\n")
    return results


def _generate_graph(results, agent_name, graphs_dir):
    """Génère un dashboard de 4 graphes avec les métriques clés pour le professeur."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        jalons = [r["Jalon"] for r in results]
        scores = [r["avg_score"] for r in results]
        lengths = [r["avg_length"] for r in results]
        times = [r["avg_time_ms"] for r in results]
        epsilons = [r.get("epsilon", None) for r in results]
        has_epsilon = any(isinstance(e, (int, float)) for e in epsilons)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        fig.suptitle(f'Dashboard de Performance : {agent_name}', fontsize=14, fontweight='bold')
        
        # 1. Score Moyen (métrique principale du prof)
        axes[0, 0].plot(jalons, scores, 'b-o', markersize=3, linewidth=1.5)
        axes[0, 0].set_title('Score Moyen (évaluation)')
        axes[0, 0].set_xlabel('Époques')
        axes[0, 0].set_ylabel('Score')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        
        # 2. Longueur Moyenne des Parties
        axes[0, 1].plot(jalons, lengths, 'g-o', markersize=3, linewidth=1.5)
        axes[0, 1].set_title('Longueur Moyenne (steps/partie)')
        axes[0, 1].set_xlabel('Époques')
        axes[0, 1].set_ylabel('Steps')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Temps par Coup
        axes[1, 0].plot(jalons, times, 'r-o', markersize=3, linewidth=1.5)
        axes[1, 0].set_title('Temps Moyen par Coup (ms)')
        axes[1, 0].set_xlabel('Époques')
        axes[1, 0].set_ylabel('ms')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Epsilon Decay (si applicable)
        if has_epsilon:
            eps_vals = [e for e in epsilons if isinstance(e, (int, float))]
            eps_jalons = [j for j, e in zip(jalons, epsilons) if isinstance(e, (int, float))]
            axes[1, 1].plot(eps_jalons, eps_vals, 'm-o', markersize=3, linewidth=1.5)
            axes[1, 1].set_title('Epsilon (Exploration → Exploitation)')
            axes[1, 1].set_xlabel('Époques')
            axes[1, 1].set_ylabel('ε')
            axes[1, 1].set_ylim(-0.05, 1.05)
            axes[1, 1].grid(True, alpha=0.3)
        else:
            axes[1, 1].text(0.5, 0.5, 'Pas d\'epsilon\n(Policy Gradient)', 
                           ha='center', va='center', fontsize=12, color='gray')
            axes[1, 1].set_title('Epsilon')
            axes[1, 1].set_xticks([])
            axes[1, 1].set_yticks([])
        
        fig.tight_layout()
        plt.savefig(os.path.join(graphs_dir, f"{agent_name}_dashboard.png"), dpi=120)
        plt.close()
    except ImportError:
        pass  # matplotlib non installé
