"""
Headless trainer (no window, much faster than main.py).

    python train.py 5        # train for 5 minutes, then save best_brain.json

Every LAYOUT_EVERY generations the current elite is stored. At the end each stored
elite is tested on 6 road layouts it has never seen, and the one that drives best
on unseen roads is saved. Then run  python main.py  to watch it.
"""
import os, sys, time, random
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import main
from car import Car
from road import Road
from network import NeuralNetwork

minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 5
road = Road(main.WIDTH / 2, main.WIDTH * 0.9)


def run(cars, brains, traffic):
    for _ in range(main.MAX_GEN_FRAMES):
        for t in traffic:
            t.update(road.borders, [], [])
        alive = 0
        for c, b in zip(cars, brains):
            c.update(road.borders, traffic, [], b)
            alive += not c.damage
        if alive == 0:
            break


def test(brain, seeds):
    """Average distance and cars passed of ONE unmutated brain on unseen layouts."""
    dist = passed = 0
    for s in seeds:
        c = Car(road.get_lane_center(1), main.START_Y, 30, 50, "AI", main.MAX_SPEED)
        c.sensor.ray_count = main.RAY_COUNT
        run([c], [brain], main.make_traffic(road, seed=s))
        dist += main.START_Y - c.best_y
        passed += c.passed
    return dist / len(seeds), passed / len(seeds)


brain = NeuralNetwork([main.RAY_COUNT, main.HIDDEN_NODES, 4])
elites, gen, t0 = [], 1, time.time()
while time.time() - t0 < minutes * 60:
    traffic = main.make_traffic(road, seed=main.layout_seed(gen))
    cars, brains = main.spawn_generation(road, brain, fresh=(gen == 1))
    run(cars, brains, traffic)
    bi = main.best_car_index(cars)
    brain = NeuralNetwork.clone(brains[bi])
    d = [main.START_Y - c.best_y for c in cars]
    print(f"gen {gen:3d}  best {max(d):5.0f}  avg {sum(d)/len(d):5.0f}  best car passed {cars[bi].passed}", flush=True)
    if gen % main.LAYOUT_EVERY == 0:
        elites.append((gen, brain))
    gen += 1
if not elites:
    elites.append((gen, brain))

print("\nTesting each saved elite on 6 unseen road layouts...")
unseen = [9000 + i for i in range(6)]
scored = []
for g, b in elites:
    avg, passed = test(b, unseen)
    scored.append((avg, passed, g, b))
    print(f"  elite from gen {g:3d}: avg distance {avg:5.0f}, cars passed {passed:4.1f}")
avg, passed, g, b = max(scored, key=lambda x: x[0])
NeuralNetwork.save(b, main.BRAIN_FILE)
print(f"\nSaved elite from gen {g} (avg distance {avg:.0f}, passes {passed:.1f} cars per run) -> {main.BRAIN_FILE}")
