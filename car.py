import math
import pygame
from controls import Controls
from sensor   import Sensor
from utils    import polys_intersect
from network  import NeuralNetwork   # moved to top: network.py doesn't import car.py

RED   = (220, 50,  50)
BLUE  = (50,  100, 220)
GRAY  = (150, 150, 150)


def _make_gray(img):
    """Precompute a grayscale copy of an image once."""
    if img is None:
        return None
    w, h = img.get_size()
    gray = pygame.Surface((w, h), pygame.SRCALPHA)
    for px in range(w):
        for py in range(h):
            r, g, b, a = img.get_at((px, py))
            lum = int(0.299 * r + 0.587 * g + 0.114 * b)
            gray.set_at((px, py), (lum, lum, lum, a))
    return gray


class Car:
    # ── tuning constants ──────────────────────────────────────────────────────
    TURN_RATE        = 0.03   # radians per frame
    STALL_LIMIT      = 240    # frames (~4 s) without forward progress -> car dies
    PROGRESS_EPS     = 0.5    # minimum forward movement that counts as progress
    COLLISION_RANGE  = 120    # only test traffic closer than this (in y)
    PASS_BONUS       = 0      # fitness reward for every traffic car left behind
    MIN_SPEED        = 0.0    # AI cars must average at least this (px/frame) over MIN_WINDOW frames,
    MIN_WINDOW       = 60     # otherwise they die -> staying behind slow traffic is not allowed

    car_image          = None
    traffic_image      = None
    car_image_gray     = None
    traffic_image_gray = None
    car_image_ghost    = None   # semi-transparent copy used for the other 99 cars

    def __init__(self, x, y, width, height, control_type="AI", max_speed=3):
        self.x      = x
        self.y      = y
        self.width  = width
        self.height = height

        self.speed        = 0.0
        self.acceleration = 0.2
        self.max_speed    = max_speed
        self.friction     = 0.05
        self.angle        = 0.0
        self.damage       = False

        self.best_y  = y
        self.fitness = 0.0
        self.stall   = 0
        self.passed  = 0
        self.check_y = y
        self.check_n = 0

        self.control_type = control_type
        self.controls     = Controls(control_type)
        self.sensor       = None

        if control_type not in ("DUMMY", "KEYS"):
            self.sensor = Sensor(self)

        # Build polygon immediately so traffic is visible to sensors on frame 1
        self.polygon = self._create_polygon()

    # ── update ────────────────────────────────────────────────────────────────
    def update(self, road_borders, traffic, events, network=None):
        if self.damage:
            return                      # dead cars cost nothing

        if self.sensor:
            self.sensor.update(road_borders, traffic)

        if self.control_type == "AI" and network and self.sensor:
            self._apply_network(network)
        else:
            self.controls.update(events)

        self._move()
        self.polygon = self._create_polygon()
        self.damage  = self._assess_damage(road_borders, traffic)

        # Progress tracking + stall detection (AI cars only)
        if self.control_type == "AI" and self.MIN_SPEED > 0:
            self.check_n += 1
            if self.check_n >= self.MIN_WINDOW:
                if self.check_y - self.y < self.MIN_SPEED * self.MIN_WINDOW:
                    self.damage = True
                self.check_y, self.check_n = self.y, 0

        if self.y < self.best_y - self.PROGRESS_EPS:
            self.best_y = self.y
            self.stall  = 0
        elif self.control_type == "AI":
            self.stall += 1
            if self.stall > self.STALL_LIMIT:
                self.damage = True

        if self.control_type == "AI":
            self.passed = sum(1 for t in traffic if t.y > self.y + 30)
        self.fitness = -self.best_y + self.PASS_BONUS * self.passed

    def _apply_network(self, network):
        inputs = [
            1 - r["offset"] if r else 0.0
            for r in self.sensor.readings
        ]
        outputs = NeuralNetwork.feed_forward(inputs, network)
        self.controls.forward = bool(outputs[0])
        self.controls.left    = bool(outputs[1])
        self.controls.right   = bool(outputs[2])
        self.controls.reverse = bool(outputs[3])

    def _assess_damage(self, road_borders, traffic):
        if self.control_type == "DUMMY":    # traffic never crashes
            return False
        for border in road_borders:
            if polys_intersect(self.polygon, border):
                return True
        for car in traffic:
            if abs(car.y - self.y) > self.COLLISION_RANGE:
                continue
            if car.polygon and polys_intersect(self.polygon, car.polygon):
                return True
        return False

    def _create_polygon(self):
        rad   = math.hypot(self.width, self.height) / 2
        alpha = math.atan2(self.width, self.height)
        pts   = []
        for angle_offset in (-alpha, alpha, math.pi - alpha, math.pi + alpha):
            a = self.angle + angle_offset
            pts.append((
                self.x - math.sin(a) * rad,
                self.y - math.cos(a) * rad
            ))
        return pts

    def _move(self):
        c = self.controls
        if c.forward: self.speed += self.acceleration
        if c.reverse: self.speed -= self.acceleration

        self.speed = max(min(self.speed, self.max_speed), -self.max_speed / 2)

        if self.speed > 0:  self.speed -= self.friction
        if self.speed < 0:  self.speed += self.friction
        if abs(self.speed) < self.friction: self.speed = 0

        if self.speed != 0:
            flip = 1 if self.speed > 0 else -1
            if c.left:  self.angle += self.TURN_RATE * flip
            if c.right: self.angle -= self.TURN_RATE * flip

        self.x -= math.sin(self.angle) * self.speed
        self.y -= math.cos(self.angle) * self.speed

    # ── draw ──────────────────────────────────────────────────────────────────
    def draw(self, surface, camera_offset_y, alpha=255):
        screen_y = self.y + camera_offset_y

        # Skip anything off-screen
        if screen_y < -100 or screen_y > surface.get_height() + 100:
            return

        is_traffic = (self.control_type == "DUMMY")

        # Ghost cars (alpha < 255) are drawn as cheap polygons, no image rotation
        if alpha == 255:
            if self.damage:
                img = Car.traffic_image_gray if is_traffic else Car.car_image_gray
            else:
                img = Car.traffic_image if is_traffic else Car.car_image
        else:
            img = None if is_traffic or self.damage else Car.car_image_ghost

        if img:
            if abs(self.angle) > 1e-6:
                img = pygame.transform.rotate(img, math.degrees(self.angle))
            rect = img.get_rect(center=(int(self.x), int(screen_y)))
            surface.blit(img, rect)
        else:
            colour = GRAY if self.damage else (BLUE if is_traffic else RED)
            pts = [(int(px), int(py + camera_offset_y)) for px, py in self.polygon]
            if len(pts) >= 3:
                if alpha == 255:
                    pygame.draw.polygon(surface, colour, pts)
                    pygame.draw.polygon(surface, (0, 0, 0), pts, 2)
                else:
                    pygame.draw.polygon(surface, colour, pts, 1)   # thin outline for ghosts

        # Sensor rays only for the highlighted, living car
        if self.sensor and alpha == 255 and not self.damage:
            self.sensor.draw(surface, camera_offset_y)