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
            # On envoie l'action au moteur, même illégale, pour déclencher la pénalité
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            if info.get("illegal_move", False):
                print(f">> Action invalide ! Pénalité physique appliquée (-10 Pts). Score : {int(env.score)}")
            
            gui.draw_board(obs, env.score)
                
    print(f"\nFIN DE PARTIE. SCORE ATTEINT : {int(env.score)}")
    
    pygame.time.wait(2500)
    pygame.quit()

if __name__ == "__main__":
    main()
