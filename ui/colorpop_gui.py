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
        
        self.margin_top = 60
        self.screen = pygame.display.set_mode((self.width, self.height + self.margin_top))
        pygame.display.set_caption("Gymnasium - ColorPop DRL")
        self.font = pygame.font.SysFont("Helvetica", 24, bold=True)
        
    def draw_board(self, observation, score):
        self.screen.fill((50, 50, 50))
        
        score_text = self.font.render(f"SCORE : {int(score)}", True, (255, 255, 255))
        self.screen.blit(score_text, (15, 15))
        
        # Dessiner tous les blocs de la matrice Gymnasium
        for r in range(self.env.height):
            for c in range(self.env.width):
                color_id = observation[r, c]
                # Effet "marge" pour séparer visuellement les cubes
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
                
                # Conversion Pixel -> Int (Action Gym)
                col = x // self.block_size
                row = y // self.block_size
                
                # Formulation scalaire mathématique (row * width + col)
                action_id = row * self.env.width + col
                return action_id
        return None
