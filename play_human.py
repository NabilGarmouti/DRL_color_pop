import pygame
from core.envs.colorpop import ColorPopEnv
from ui.colorpop_gui import ColorPopGUI

def main():
    # Instanciation Moteur
    env = ColorPopEnv(width=10, height=10, num_colors=4)
    gui = ColorPopGUI(env)
    
    obs, info = env.reset()
    gui.draw_board(obs, env.score)
    
    done = False
    
    print("\n[JEU HUMAIN ACTIF]")
    print("Objectif : Cliquez sur des blocs contigus de même couleur.")
    print("Règle    : Minimum 2 blocs. La destruction applique une gravité matricielle.")
    print("Bonus    : Vidage complet = +1000 Pts.")
    
    while not done:
        action = gui.handle_events()
        
        if action is not None:
            legal_actions = info.get("legal_actions", [])
            
            # Vérification via le Masque fourni par l'Environnement
            if action in legal_actions:
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                gui.draw_board(obs, env.score)
            else:
                print(">> Action invalide (clic sur case vide ou seule)")
                
    print(f"\nFIN DE PARTIE. SCORE ATTEINT : {int(env.score)}")
    
    pygame.time.wait(2500)
    pygame.quit()

if __name__ == "__main__":
    main()
