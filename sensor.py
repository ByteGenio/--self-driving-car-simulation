import math
import pygame
from utils import lerp, get_intersection

YELLOW = (255, 255, 0)
BLACK  = (0, 0, 0)

class Sensor:
    def __init__(self, car):
        self.car        = car
        self.ray_count  = 5
        self.ray_length = 150
        self.ray_spread = math.pi / 2
        self.rays       = []
        self.readings   = []

    def update(self, road_borders, traffic):
        self._cast_rays()
        self.readings = []
        for ray in self.rays:
            self.readings.append(self._get_reading(ray, road_borders, traffic))

    def _get_reading(self, ray, road_borders, traffic):
        touches = []

        for border in road_borders:
            touch = get_intersection(ray[0], ray[1], border[0], border[1])
            if touch:
                touches.append(touch)

        for car in traffic:
            # skip traffic that is too far away to matter (big speed-up)
            if abs(car.y - self.car.y) > self.ray_length + 60:
                continue
            poly = car.polygon
            for j in range(len(poly)):
                touch = get_intersection(
                    ray[0], ray[1],
                    poly[j],
                    poly[(j + 1) % len(poly)]
                )
                if touch:
                    touches.append(touch)

        if not touches:
            return None
        min_offset = min(t["offset"] for t in touches)
        return next(t for t in touches if t["offset"] == min_offset)

    def _cast_rays(self):
        self.rays = []
        for i in range(self.ray_count):
            t = 0.5 if self.ray_count == 1 else i / (self.ray_count - 1)
            ray_angle = lerp(self.ray_spread / 2, -self.ray_spread / 2, t) + self.car.angle

            start = (self.car.x, self.car.y)
            end   = (
                self.car.x - math.sin(ray_angle) * self.ray_length,
                self.car.y - math.cos(ray_angle) * self.ray_length
            )
            self.rays.append([start, end])

    def draw(self, surface, offset_y):
        # nothing to draw until update() has run at least once
        if len(self.rays) != self.ray_count or len(self.readings) != self.ray_count:
            return
        for i in range(self.ray_count):
            start = self.rays[i][0]
            end   = self.rays[i][1]
            if self.readings[i]:
                end = (self.readings[i]["x"], self.readings[i]["y"])

            sx, sy = start[0], start[1] + offset_y
            ex, ey = end[0],   end[1]   + offset_y

            pygame.draw.line(surface, YELLOW, (int(sx), int(sy)), (int(ex), int(ey)), 2)
            if self.readings[i]:
                pygame.draw.line(surface, BLACK, (int(ex), int(ey)),
                                  (int(self.rays[i][1][0]), int(self.rays[i][1][1] + offset_y)), 2)