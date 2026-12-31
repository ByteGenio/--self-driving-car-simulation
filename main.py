"""
Self-Driving Car — Genetic Algorithm / Neuroevolution
=====================================================
Controls
  M            → toggle manual mode (drive one car yourself with arrow keys)
  Arrow keys   → drive the manual car (only while manual mode is on)
  S            → save best brain to disk
  R            → reset / discard saved brain and start fresh
  ESC          → quit

How it works
  Each generation spawns N_CARS AI cars with the same base brain + mutation.
  The car that travels furthest wins; its brain seeds the next generation.
  Fitness = distance traveled north (lower y = better).
"""

import sys, os, random

# Force the window to open at a visible, on-screen position (helps on some
# Windows setups where the window can otherwise open off-screen or hidden).
os.environ['SDL_VIDEO_WINDOW_POS'] = "50,50"

import pygame

from road      import Road
from car       import Car
from network   import NeuralNetwork
import visualizer

# ── tuneable parameters ───────────────────────────────────────────────────────
N_CARS        = 100          # population per generation
MUTATION_RATE = 0.1          # 0.0 = clone, 1.0 = random; try 0.05–0.2
RAY_COUNT     = 5            # sensor rays (also sets network input size)
HIDDEN_NODES  = 6            # neurons in the hidden layer
MAX_SPEED     = 3            # car speed cap
MAX_GEN_FRAMES = 1800        # a generation ends after ~30 s even if cars survive
BRAIN_FILE    = "best_brain.json"
TRAFFIC_SPEED = 1            # traffic top speed (AI cars use MAX_SPEED=3) -> slow traffic must be overtaken
MIN_SPEED     = 1.3          # AI cars must average this speed (px/frame) or they die: no tailgating!
LAYOUT_EVERY  = 5            # new random road layout every N generations
START_Y       = 100          # where cars start (distance = start_y - y)

WIDTH         = 200
NETWORK_WIDTH = 300
FPS           = 60
BG            = (169, 169, 169)


def load_image(path, w, h):
    if not os.path.exists(path):
        return None
    try:
        img = pygame.image.load(path).convert_alpha()
        return pygame.transform.smoothscale(img, (w, h))
    except Exception as e:
        print(f"[warn] {path}: {e}")
        return None


Car.MIN_SPEED = MIN_SPEED


def layout_seed(generation):
    return (generation - 1) // LAYOUT_EVERY


def make_traffic(road, seed=None, rows=60):
    """Random traffic, different every generation so cars can't memorise one road.
    Never blocks all 3 lanes in a row, so a gap always exists."""
    rng = random.Random(seed)
    traffic = []
    for k in range(rows):
        for lane in rng.sample(range(3), rng.choice([1, 2])):
            traffic.append(Car(road.get_lane_center(lane), -100 - k * 180, 30, 50, "DUMMY", TRAFFIC_SPEED))
    return traffic


def spawn_generation(road, base_brain, fresh=False):
    """
    Clone the best brain N_CARS times, mutating each copy.
    The first car is an exact clone (elitism) so we never lose the best.
    """
    cars    = []
    brains  = []
    for i in range(N_CARS):
        car = Car(road.get_lane_center(1), 100, 30, 50, "AI", MAX_SPEED)
        car.sensor.ray_count = RAY_COUNT
        if base_brain and not fresh:
            amount = 0.0 if i == 0 else MUTATION_RATE   # elite copy first
            brain  = NeuralNetwork.mutate(base_brain, amount)
        else:
            brain = NeuralNetwork([RAY_COUNT, HIDDEN_NODES, 4])
        cars.append(car)
        brains.append(brain)
    return cars, brains


def best_car_index(cars):
    return max(range(len(cars)), key=lambda i: cars[i].fitness)


def main():
    print(">>> main() started")

    pygame.init()
    print(">>> pygame.init() done")

    screen = pygame.display.set_mode((WIDTH + NETWORK_WIDTH, 700), pygame.RESIZABLE)
    print(">>> window created, size =", screen.get_size())

    pygame.display.set_caption("Self-Driving Car — Genetic Algorithm")
    clock  = pygame.time.Clock()
    font   = pygame.font.SysFont("Arial", 14)
    print(">>> font loaded")

    Car.car_image     = load_image("car.png",     30, 50)
    Car.traffic_image = load_image("traffic.png", 30, 50)
    from car import _make_gray
    Car.car_image_gray     = _make_gray(Car.car_image)
    Car.traffic_image_gray = _make_gray(Car.traffic_image)
    if Car.car_image is not None:
        Car.car_image_ghost = Car.car_image.copy()
        Car.car_image_ghost.set_alpha(70)          # real see-through ghost cars
    print(">>> images loaded (car:", Car.car_image is not None, ", traffic:", Car.traffic_image is not None, ")")

    road    = Road(WIDTH / 2, WIDTH * 0.9)
    print(">>> road created")

    traffic = make_traffic(road, seed=layout_seed(1))
    print(">>> traffic created, count =", len(traffic))

    # ── load or create seed brain ─────────────────────────────────────────────
    seed_brain = NeuralNetwork([RAY_COUNT, HIDDEN_NODES, 4])
    has_saved = NeuralNetwork.load(seed_brain, BRAIN_FILE)   # False if file missing
    print(">>> seed brain ready")

    cars, brains = spawn_generation(road, seed_brain, fresh=not has_saved)
    print(">>> cars spawned, count =", len(cars))

    generation   = 1
    gen_frames   = 0
    best_idx     = 0
    manual_mode  = False
    player_car   = None
    history      = []        # (best, average) distance of every finished generation
    ARROWS       = (pygame.K_UP, pygame.K_DOWN, pygame.K_LEFT, pygame.K_RIGHT)

    print(">>> entering main loop")
    running = True
    frame_count = 0
    while running:
        events = pygame.event.get()
        for event in events:
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                if event.key == pygame.K_s:
                    NeuralNetwork.save(brains[best_idx], BRAIN_FILE)
                    print(f"[gen {generation}] brain saved  fitness={cars[best_idx].fitness:.0f}")
                if event.key == pygame.K_r:
                    if os.path.exists(BRAIN_FILE):
                        os.remove(BRAIN_FILE)
                    seed_brain   = NeuralNetwork([RAY_COUNT, HIDDEN_NODES, 4])
                    cars, brains = spawn_generation(road, seed_brain, fresh=True)
                    traffic      = make_traffic(road, seed=layout_seed(1))
                    generation   = 1
                    gen_frames   = 0
                    history.clear()
                    print("[reset] starting fresh")
                if event.key == pygame.K_m:
                    manual_mode = not manual_mode
                    if manual_mode:
                        player_car = Car(road.get_lane_center(1), START_Y, 30, 50, "KEYS", MAX_SPEED)
                        print("[manual] ON — drive the car marked YOU with the arrow keys")
                    else:
                        player_car = None
                        print("[manual] OFF — back to AI-only")
                # Pressing any arrow key starts manual mode (or restarts it after a crash)
                if event.key in ARROWS and (player_car is None or player_car.damage):
                    manual_mode = True
                    player_car  = Car(road.get_lane_center(1), START_Y, 30, 50, "KEYS", MAX_SPEED)
                    print("[manual] ON — drive the car marked YOU with the arrow keys")

        win_h = screen.get_height()

        # ── update player car (manual mode) ────────────────────────────────────
        if player_car:
            player_car.update(road.borders, traffic, events)

        # ── update traffic ────────────────────────────────────────────────────
        for car in traffic:
            car.update(road.borders, [], events)

        # ── update all AI cars ────────────────────────────────────────────────
        alive = 0
        for i, car in enumerate(cars):
            car.update(road.borders, traffic, events, brains[i])
            if not car.damage:
                alive += 1

        best_idx = best_car_index(cars)

        # ── auto-advance generation when all cars are dead ────────────────────
        gen_frames += 1
        if alive == 0 or gen_frames > MAX_GEN_FRAMES:
            dists = [c.fitness + START_Y for c in cars]
            best_d, avg_d = max(dists), sum(dists) / len(dists)
            history.append((best_d, avg_d))
            print(f"[gen {generation}] best={best_d:.0f}  avg={avg_d:.0f}  still alive at end={alive}")
            generation  += 1
            gen_frames   = 0
            seed_brain   = NeuralNetwork.clone(brains[best_idx])
            NeuralNetwork.save(seed_brain, BRAIN_FILE)      # auto-save every generation
            cars, brains = spawn_generation(road, seed_brain)
            traffic      = make_traffic(road, seed=layout_seed(generation))
            best_idx     = 0

        # ── camera: follow the player if manual mode, otherwise best live car ──
        if player_car:
            focus_car = player_car
        else:
            focus_car = cars[best_idx]
        camera_offset  = -focus_car.y + win_h * 0.7

        # ── draw ──────────────────────────────────────────────────────────────
        screen.fill(BG)
        road.draw(screen, camera_offset)

        for car in traffic:
            car.draw(screen, camera_offset)

        # Draw ghost cars (semi-transparent)
        for i, car in enumerate(cars):
            if i != best_idx and not car.damage:      # dead cars are hidden
                car.draw(screen, camera_offset, alpha=30)

        # Draw best car on top
        focus_car.draw(screen, camera_offset)
        if player_car and player_car is not focus_car:
            player_car.draw(screen, camera_offset)
        if player_car:                                 # mark the human-driven car
            px, py = int(player_car.x), int(player_car.y + camera_offset)
            col = (255, 60, 60) if player_car.damage else (60, 255, 60)
            pygame.draw.circle(screen, col, (px, py), 34, 3)
            screen.blit(font.render("YOU", True, col), (px - 12, py - 52))

        # ── HUD ───────────────────────────────────────────────────────────────
        last = history[-1] if history else None
        if player_car:
            status = "crashed: press arrow" if player_car.damage else "driving"
        else:
            status = "OFF (M or arrows)"
        hud_lines = [
            f"Generation : {generation}",
            f"Alive      : {alive}/{N_CARS}",
            f"Distance   : {focus_car.fitness + START_Y:.0f}",
            "Last gen: " + (f"best {last[0]:.0f}, avg {last[1]:.0f}" if last else "-"),
            f"Manual: {status}",
            "",
            "M = manual drive   S = save",
            "R = reset          Esc = quit",
        ]
        for i, line in enumerate(hud_lines):
            surf = font.render(line, True, (255, 255, 255), (0, 0, 0))
            screen.blit(surf, (6, 6 + i * 18))

        # ── network panel (top) + progress chart (bottom) ──────────────────────
        chart_h  = int(win_h * 0.28)
        net_rect = pygame.Rect(WIDTH, 0, NETWORK_WIDTH, win_h - chart_h)
        pygame.draw.rect(screen, (40, 40, 40), pygame.Rect(WIDTH, 0, NETWORK_WIDTH, win_h))
        visualizer.draw_network(screen, brains[best_idx], net_rect)
        visualizer.draw_chart(screen, pygame.Rect(WIDTH, win_h - chart_h, NETWORK_WIDTH, chart_h), history)

        pygame.display.flip()
        clock.tick(FPS)

        frame_count += 1
        if frame_count == 1:
            print(">>> first frame rendered")

    print(">>> main loop exited, running =", running)
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()