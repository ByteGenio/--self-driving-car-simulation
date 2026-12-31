import pygame
from utils import lerp

WHITE = (255, 255, 255)
GRAY  = (100, 100, 100)

INFINITY = 1_000_000


class Road:
    def __init__(self, x, width, lane_count=3):
        self.x = x
        self.width = width
        self.lane_count = lane_count

        self.left  = x - width / 2
        self.right = x + width / 2
        self.top    = -INFINITY
        self.bottom =  INFINITY

        tl = (self.left,  self.top)
        tr = (self.right, self.top)
        bl = (self.left,  self.bottom)
        br = (self.right, self.bottom)

        self.borders = [[tl, bl], [tr, br]]

    def get_lane_center(self, lane_index):
        lane_width = self.width / self.lane_count
        lane_index = min(lane_index, self.lane_count - 1)
        return self.left + lane_width / 2 + lane_index * lane_width

    def draw(self, surface, camera_offset_y):
        """Draw the road onto the surface, offset by camera_offset_y."""

        # Fill road background
        road_rect = pygame.Rect(self.left, 0, self.width, surface.get_height())
        pygame.draw.rect(surface, GRAY, road_rect)

        # Dashed lane dividers
        dash_len   = 20
        gap_len    = 20
        total      = dash_len + gap_len
        vis_top    = -camera_offset_y
        vis_bottom = vis_top + surface.get_height()

        for i in range(1, self.lane_count):
            x = lerp(self.left, self.right, i / self.lane_count)
            # Start from the first dash that is visible
            start_dash = int(vis_top // total) * total
            y = start_dash
            while y < vis_bottom:
                sy = y + camera_offset_y
                ey = min(y + dash_len, vis_bottom) + camera_offset_y
                pygame.draw.line(surface, WHITE,
                                 (int(x), int(sy)),
                                 (int(x), int(ey)), 3)
                y += total

        # Solid road borders
        for border in self.borders:
            sx = border[0][0]
            sy = border[0][1] + camera_offset_y
            ex = border[1][0]
            ey = border[1][1] + camera_offset_y
            # Clamp to screen
            sy = max(sy, -10)
            ey = min(ey, surface.get_height() + 10)
            pygame.draw.line(surface, WHITE,
                             (int(sx), int(sy)),
                             (int(ex), int(ey)), 4)
