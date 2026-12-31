import pygame


class Controls:
    def __init__(self, control_type):
        self.forward = False
        self.left    = False
        self.right   = False
        self.reverse = False
        self.type    = control_type

        if control_type == "DUMMY":
            self.forward = True

    def update(self, events):
        """Call once per frame with the event list (only needed for KEYS type)."""
        if self.type != "KEYS":
            return

        keys = pygame.key.get_pressed()
        self.forward = bool(keys[pygame.K_UP])
        self.left    = bool(keys[pygame.K_LEFT])
        self.right   = bool(keys[pygame.K_RIGHT])
        self.reverse = bool(keys[pygame.K_DOWN])
