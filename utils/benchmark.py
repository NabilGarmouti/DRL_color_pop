import time
import os
import json
import csv
import numpy as np

def evaluate_agent(agent, env_class, env_kwargs, eval_episodes=50):
    """
    Exécute l'agent en mode ÉVALUATION SÈCHE (Epsilon=0).
    Capture les 3 métriques obligatoires du syllabus : 
    - Score Moyen
    - Temps d'un coup (ms)
    - Longueur de la partie (steps)
    """
    scores = []
    move_times_ms = []
    game_lengths = []
    
    env = env_class(**env_kwargs)
    
    for _ in range(eval_episodes):
        env.reset()
        state = env.encode_state()
        done = False
        steps = 0
        
        while not done:
            legal = env.get_available_actions()
            if not legal: break
            
            t0 = time.time()
            action = agent.get_action(state, legal, evaluate=True)
            t1 = time.time()
            move_times_ms.append((t1 - t0) * 1000.0)
            
            _, _, done, _ = env.step(action)
            state = env.encode_state()
            steps += 1
            
        # P1 vs P2 (Zero-Sum) : on récupère le score brut du joueur principal
        max_score = float(max(env.scores[1], env.scores[-1]))
        scores.append(max_score)
        game_lengths.append(steps)
        
    return {
        "avg_score": float(np.mean(scores)),
        "avg_time_ms": float(np.mean(move_times_ms)) if move_times_ms else 0.0,
        "avg_length": float(np.mean(game_lengths))
    }

def run_training_campaign(agent_name, agent, env_class, env_kwargs, total_episodes=100000):
    """
    Le Laboratoire. Entraîne l'I.A et la met en pause aux Jalons du Professeur pour extraire 
    les vraies performances pures (sans le bruit aléatoire de l'exploration apprentissage).
    """
    checkpoints = [1000, 10000, 100000]
    results = []
    
    env = env_class(**env_kwargs)
    
    print(f"\n🚀 Lancement Campagne : {agent_name} sur {total_episodes} parties.")
    
    # Évaluation Initiale (Random - Avant apprentissage)
    init_metrics = evaluate_agent(agent, env_class, env_kwargs)
    results.append({"Jalon": 0, **init_metrics})
    print(f" > Jalon 0 (Hasard) | Score: {init_metrics['avg_score']:.1f} | Tps/Coup: {init_metrics['avg_time_ms']:.2f}ms | Long: {init_metrics['avg_length']:.1f}")
    
    for ep in range(1, total_episodes + 1):
        env.reset()
        state = env.encode_state()
        done = False
        
        while not done:
            legal = env.get_available_actions()
            if not legal: break
            
            action = agent.get_action(state, legal, evaluate=False) # Mode Entraînement
            _, reward, done, _ = env.step(action)
            next_state = env.encode_state()
            next_legal = env.get_available_actions()
            
            # Injection dans n'importe quel Agent compatible
            agent.remember(state, action, reward, next_state, done, next_legal)
            agent.train_step()
            state = next_state
            
        if hasattr(agent, "decay_epsilon"):
            agent.decay_epsilon()
            
        # Tracker de progression demandé par l'utilisateur
        if ep % max(1, (total_episodes // 10)) == 0 and ep not in checkpoints and ep != total_episodes:
            print(f"   ... Entraînement en cours : Époche {ep}/{total_episodes} ...")
            
        # Vérification Checkpoint Syllabus
        if ep in checkpoints or ep == total_episodes:
            if ep != 0 and ep in checkpoints: # L'évaluation Jalon 0 est déjà faite
                metrics = evaluate_agent(agent, env_class, env_kwargs)
                results.append({"Jalon": ep, **metrics})
                print(f" > JALON {ep} Atteint | Score Eval: {metrics['avg_score']:.1f} | Tps: {metrics['avg_time_ms']:.2f}ms | Long: {metrics['avg_length']:.1f}")

            # [PATCH CRITIQUE] Sauvegarde immédiate du CSV de tous les jalons franchis 
            os.makedirs("docs/metrics_data", exist_ok=True)
            csv_path = f"docs/metrics_data/{agent_name}_benchmark.csv"
            with open(csv_path, mode='w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=["Jalon", "avg_score", "avg_time_ms", "avg_length"])
                writer.writeheader()
                writer.writerows(results)

    print(f"✅ Analyse Empirique de {agent_name} terminée et sauvegardée dans {csv_path} !\n")
    return results
