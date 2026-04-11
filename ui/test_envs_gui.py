import pygame
import numpy as np

# Couleurs
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (200, 200, 200)
BLUE = (50, 150, 255)
RED = (255, 50, 50)
GREEN = (50, 255, 50)

def draw_line_world(env):
    pygame.init()
    cell_size = 100
    width = env.size * cell_size
    height = cell_size * 2
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Test Environnement : Line World 1D")
    font = pygame.font.Font(None, 36)
    
    obs, _ = env.reset()
    done = False
    
    while not done:
        screen.fill(WHITE)
        for i in range(env.size):
            rect = pygame.Rect(i*cell_size, cell_size//2, cell_size, cell_size)
            pygame.draw.rect(screen, GRAY, rect, 2)
            
            # Cible
            if i == env.size - 1:
                pygame.draw.rect(screen, GREEN, rect)
                
            # Joueur
            if i == obs:
                pygame.draw.circle(screen, BLUE, rect.center, cell_size//3)
                
        text = font.render(f"Jouez avec les Flèches (Gauche/Droite)", True, BLACK)
        screen.blit(text, (10, 10))
        pygame.display.flip()
        
        action = None
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                done = True
                pygame.quit()
                return
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_LEFT: action = 0
                elif event.key == pygame.K_RIGHT: action = 1
                
        if action is not None:
            if action in env.get_available_actions():
                obs, reward, done, _ = env.step(action)
                if done:
                    print(f"[Line World] Gagné ! Récompense finale : {reward}")
                    pygame.time.wait(2000)
                    
    pygame.quit()

def draw_grid_world(env):
    pygame.init()
    cell_size = 80
    width = env.size * cell_size
    height = env.size * cell_size + 50
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Test Environnement : Grid World 2D")
    font = pygame.font.Font(None, 30)
    
    obs, _ = env.reset()
    done = False
    
    while not done:
        screen.fill(WHITE)
        instruction = font.render("Jouez avec les flèches directionnelles", True, BLACK)
        screen.blit(instruction, (10, 15))
        
        for r in range(env.size):
            for c in range(env.size):
                rect = pygame.Rect(c*cell_size, r*cell_size+50, cell_size, cell_size)
                pygame.draw.rect(screen, GRAY, rect, 2)
                if r == env.goal[0] and c == env.goal[1]:
                    pygame.draw.rect(screen, GREEN, rect)
                if r == obs[0] and c == obs[1]:
                    pygame.draw.circle(screen, BLUE, rect.center, cell_size//3)
                    
        pygame.display.flip()
        
        action = None
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_UP: action = 0
                elif event.key == pygame.K_DOWN: action = 1
                elif event.key == pygame.K_LEFT: action = 2
                elif event.key == pygame.K_RIGHT: action = 3
                
        if action is not None:
            if action in env.get_available_actions():
                obs, reward, done, _ = env.step(action)
                if done:
                    print(f"[Grid World] Sortie atteinte ! Récompense finale : {reward}")
                    pygame.time.wait(2000)
    pygame.quit()

def draw_tic_tac_toe(env):
    pygame.init()
    cell_size = 120
    width = 3 * cell_size
    height = 3 * cell_size + 50
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Test Environnement : Tic-Tac-Toe")
    font_large = pygame.font.Font(None, 80)
    font_small = pygame.font.Font(None, 30)
    
    obs, _ = env.reset()
    done = False
    
    real_board = np.zeros((3,3), dtype=np.int8)
    real_player = 1
    
    while not done:
        screen.fill(WHITE)
        
        for i in range(1, 3):
            pygame.draw.line(screen, BLACK, (0, i*cell_size+50), (width, i*cell_size+50), 3)
            pygame.draw.line(screen, BLACK, (i*cell_size, 50), (i*cell_size, height), 3)
            
        for r in range(3):
            for c in range(3):
                val = real_board[r, c]
                rect = pygame.Rect(c*cell_size, r*cell_size+50, cell_size, cell_size)
                if val == 1:
                    text = font_large.render("X", True, BLUE)
                    screen.blit(text, text.get_rect(center=rect.center))
                elif val == -1:
                    text = font_large.render("O", True, RED)
                    screen.blit(text, text.get_rect(center=rect.center))
                    
        instruction = font_small.render(f"Clic - Tour du joueur {'X' if real_player == 1 else 'O'}", True, BLACK)
        screen.blit(instruction, (10, 15))
        
        pygame.display.flip()
        
        action = None
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
            elif event.type == pygame.MOUSEBUTTONDOWN:
                mx, my = event.pos
                if my > 50: # En dessous du header
                    c = mx // cell_size
                    r = (my - 50) // cell_size
                    action = r * 3 + c
                    
        if action is not None:
            legal = env.get_available_actions()
            if action in legal:
                obs, reward, done, _ = env.step(action)
                row, col = divmod(action, 3)
                real_board[row, col] = real_player
                
                if not done:
                    real_player *= -1
                else:
                    if reward == 1.0:
                        print(f"[TicTacToe] Le joueur {'X' if real_player == 1 else 'O'} remporte la victoire !")
                    else:
                        print("[TicTacToe] Match Nul !")
                        
                    # Redraw frame finale
                    screen.fill(WHITE)
                    for rr in range(3):
                        for cc in range(3):
                            v = real_board[rr, cc]
                            rt = pygame.Rect(cc*cell_size, rr*cell_size+50, cell_size, cell_size)
                            if v == 1: screen.blit(font_large.render("X", True, BLUE), font_large.render("X", True, BLUE).get_rect(center=rt.center))
                            elif v == -1: screen.blit(font_large.render("O", True, RED), font_large.render("O", True, RED).get_rect(center=rt.center))
                    pygame.display.flip()
                    pygame.time.wait(2500)
                    
    pygame.quit()

def draw_tic_tac_toe_vs_mcts(env):
    """Soutenance Démo : Affronter l'Arbre MCTS (Heuristique)."""
    from core.algorithms.mcts import MCTSAgent
    pygame.init()
    cell_size = 120
    width = 3 * cell_size
    height = 3 * cell_size + 50
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Soutenance : Vous vs MCTS (O)")
    font_large = pygame.font.Font(None, 80)
    font_small = pygame.font.Font(None, 24)
    
    agent = MCTSAgent(num_simulations=1500)
    obs, _ = env.reset()
    done = False
    
    real_board = np.zeros((3,3), dtype=np.int8)
    real_player = 1
    
    while not done:
        screen.fill(WHITE)
        for i in range(1, 3):
            pygame.draw.line(screen, BLACK, (0, i*cell_size+50), (width, i*cell_size+50), 3)
            pygame.draw.line(screen, BLACK, (i*cell_size, 50), (i*cell_size, height), 3)
            
        for r in range(3):
            for c in range(3):
                val = real_board[r, c]
                rect = pygame.Rect(c*cell_size, r*cell_size+50, cell_size, cell_size)
                if val == 1: screen.blit(font_large.render("X", True, BLUE), font_large.render("X", True, BLUE).get_rect(center=rect.center))
                elif val == -1: screen.blit(font_large.render("O", True, RED), font_large.render("O", True, RED).get_rect(center=rect.center))
                    
        instruction = font_small.render("À Vous (X)" if real_player == 1 else "L'Arbre MCTS calcule (O)...", True, BLACK)
        screen.blit(instruction, (10, 15))
        pygame.display.flip()
        
        action = None
        if real_player == -1:
            pygame.time.wait(100)
            action = agent.get_action(obs, env.get_available_actions(), env)
        else:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    mx, my = event.pos
                    if my > 50:
                        cc = mx // cell_size
                        rr = (my - 50) // cell_size
                        action = rr * 3 + cc
                        
        if action is not None:
            legal = env.get_available_actions()
            if action in legal:
                obs, reward, done, _ = env.step(action)
                row, col = divmod(action, 3)
                real_board[row, col] = real_player
                
                if not done:
                    real_player *= -1
                else:
                    if reward == 1.0: print("VICTOIRE !")
                    else: print("EGALITÉ (Le MCTS ne perd jamais) !")
                    
                    screen.fill(WHITE)
                    for rr in range(3):
                        for cc in range(3):
                            v = real_board[rr, cc]
                            rt = pygame.Rect(cc*cell_size, rr*cell_size+50, cell_size, cell_size)
                            if v == 1: screen.blit(font_large.render("X", True, BLUE), font_large.render("X", True, BLUE).get_rect(center=rt.center))
                            elif v == -1: screen.blit(font_large.render("O", True, RED), font_large.render("O", True, RED).get_rect(center=rt.center))
                    pygame.display.flip()
                    pygame.time.wait(2500)
                    
    pygame.quit()
