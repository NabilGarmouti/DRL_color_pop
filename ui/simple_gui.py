import pygame
import sys
import math
import numpy as np

class PygameGUI:
    """Classe totalement décorrélée du métier, gère purement l'IHM et pygame."""
    def __init__(self, cols=7, rows=6, square_side=100):
        self.cols = cols
        self.rows = rows
        self.square_side = square_side
        self.width = cols * square_side
        self.height = (rows + 1) * square_side # +1 ligne en haut pour tracker le curseur avant lacher
        self.size = (self.width, self.height)
        self.radius = int(square_side / 2 - 5)
        
        # Colors primitives
        self.BLUE = (0, 0, 255)
        self.BLACK = (0, 0, 0)
        self.RED = (255, 0, 0)
        self.YELLOW = (255, 255, 0)
        
        pygame.init()
        self.screen = pygame.display.set_mode(self.size)
        pygame.display.set_caption("Connect Four DRL - Demo")
        self.font = pygame.font.SysFont("monospace", 50)
        
    def draw_board(self, board_array: np.ndarray):
        """
        Dessine le plateau à partir de la matrice brute de l'environnement.
        (Matrice 6x7, valeurs -1, 0, 1)
        """
        for c in range(self.cols):
            for r in range(self.rows):
                # on trace le fond en bas pour laisser l'entete de jeu vide
                pygame.draw.rect(self.screen, self.BLUE, (c*self.square_side, r*self.square_side+self.square_side, self.square_side, self.square_side))
                
                # Check piece value
                piece = board_array[r][c]
                
                if piece == 0:
                    color = self.BLACK
                elif piece == 1:
                    color = self.RED
                elif piece == -1:
                    color = self.YELLOW
                    
                pygame.draw.circle(self.screen, color, (int(c*self.square_side+self.square_side/2), int(r*self.square_side+self.square_side+self.square_side/2)), self.radius)
        
        pygame.display.update()

    def get_action_from_event(self) -> int:
        """
        Attend et capture un évènement Pygame ciblé.
        Retourne l'indice (0-6) de la colonne cliquée par l'utilisateur.
        """
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                    
                # Aperçu du jeton suivant la souris
                if event.type == pygame.MOUSEMOTION:
                    pygame.draw.rect(self.screen, self.BLACK, (0,0, self.width, self.square_side))
                    posx = event.pos[0]
                    pygame.draw.circle(self.screen, self.RED, (posx, int(self.square_side/2)), self.radius)
                    pygame.display.update()
                
                # Validation by click
                if event.type == pygame.MOUSEBUTTONDOWN:
                    pygame.draw.rect(self.screen, self.BLACK, (0,0, self.width, self.square_side))
                    posx = event.pos[0]
                    col = int(math.floor(posx/self.square_side))
                    return col

    def draw_win(self, winner_name: str):
        pygame.draw.rect(self.screen, self.BLACK, (0,0, self.width, self.square_side))
        text = self.font.render(f"Victoire: {winner_name}!", True, (255, 255, 255))
        self.screen.blit(text, (40, 10))
        pygame.display.update()
        pygame.time.wait(3000)

    def draw_draw(self):
        pygame.draw.rect(self.screen, self.BLACK, (0,0, self.width, self.square_side))
        text = self.font.render("Egalite parfaite !", True, (255, 255, 255))
        self.screen.blit(text, (40, 10))
        pygame.display.update()
        pygame.time.wait(3000)
