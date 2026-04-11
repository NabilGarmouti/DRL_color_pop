import pygame
import numpy as np
import sys

# Charte Graphique du ColorPop
COLORS = {
    0: (30, 30, 30),      # Vide (Noir / Gris foncé)
    1: (230, 60, 60),     # Rouge
    2: (60, 120, 230),    # Bleu
    3: (60, 210, 60),     # Vert
    4: (230, 210, 60),    # Jaune
    5: (200, 60, 230)     # Violet
}

class ColorPopGUI:
    def __init__(self, env):
        pygame.init()
        self.env = env
        self.block_size = 50
        self.width = env.width * self.block_size
        self.height = env.height * self.block_size
        
        self.margin_top = 80
        self.screen = pygame.display.set_mode((self.width, self.height + self.margin_top))
        pygame.display.set_caption("ColorPop DRL (Tour par Tour)")
        self.font = pygame.font.SysFont("Helvetica", 20, bold=True)
        
    def draw_board(self, observation, scores, current_player):
        self.screen.fill((50, 50, 50))
        
        # Affichage du statut Multi-Joueurs
        score_p1 = self.font.render(f"P1 (Vous): {int(scores[1])}", True, (100, 255, 100) if current_player == 1 else (200, 200, 200))
        score_p2 = self.font.render(f"P2 (IA): {int(scores[-1])}", True, (255, 100, 100) if current_player == -1 else (200, 200, 200))
        
        turn_str = "A VOUS DE JOUER" if current_player == 1 else "L'IA RÉFLÉCHIT..."
        turn_text = self.font.render(turn_str, True, (255, 200, 0))
        
        # Affichage de la couleur secrète de M1
        secret_color_id = self.env.secret_colors[1]
        secret_text = self.font.render("Votre Couleur :", True, (255, 255, 255))
        
        self.screen.blit(score_p1, (15, 15))
        self.screen.blit(score_p2, (self.width - 130, 15))
        self.screen.blit(turn_text, (self.width // 2 - turn_text.get_width()//2, 15))
        
        self.screen.blit(secret_text, (self.width // 2 - 80, 45))
        pygame.draw.rect(self.screen, COLORS.get(secret_color_id, COLORS[0]), pygame.Rect(self.width // 2 + 60, 45, 20, 20), border_radius=4)
        
        for r in range(self.env.height):
            for c in range(self.env.width):
                color_id = observation[r, c]
                rect = pygame.Rect(
                    c * self.block_size + 2, 
                    r * self.block_size + self.margin_top + 2, 
                    self.block_size - 4, 
                    self.block_size - 4
                )
                pygame.draw.rect(self.screen, COLORS.get(color_id, COLORS[0]), rect, border_radius=6)
                
        pygame.display.flip()
        
    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                x, y = event.pos
                y -= self.margin_top
                if y < 0: return None
                col = x // self.block_size
                row = y // self.block_size
                return row * self.env.width + col
        return None
