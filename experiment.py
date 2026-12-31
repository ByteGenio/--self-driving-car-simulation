"""
Before/after experiment: do the new rules really make cars overtake?

    python experiment.py              # 3 seeds x 40 generations per setup (about 15-25 min)
    python experiment.py 2 20         # quick check: 2 seeds x 20 generations

Setups compared
  old rules : traffic speed 2, no minimum speed, new road every generation
  new rules : traffic speed 1, minimum speed 1.3, new road every 5 generations

Fair test: every trained brain is picked using VALIDATION roads, then judged once on
separate TEST roads (slow traffic, no kill rule), measuring cars overtaken and distance.
Results are printed, and saved to experiment_results.csv (and a chart if matplotlib is installed).
"""
import os, sys, csv, random, statistics as st
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import main
from car import Car
from road import Road
from network import NeuralNetwork

SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
GENS  = int(sys.argv[2]) if len(sys.argv) > 2 else 40
VALID = [5000 + i for i in range(4)]     # used to choose which saved brain to keep
TEST  = [9000 + i for i in range(10)]    # never used for choosing anything

SETUPS = {
    "old rules": dict(traffic_speed=2, min_speed=0.0, layout_every=1),
    "new rules": dict(traffic_speed=1, min_speed=1.3, layout_every=5),
}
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


def apply(cfg):
    main.TRAFFIC_SPEED, Car.MIN_SPEED, main.LAYOUT_EVERY = cfg["traffic_speed"], cfg["min_speed"], cfg["layout_every"]


def evaluate(brain, seeds):
    """Same slow-traffic test road for everyone, no minimum-speed rule."""
    apply(dict(traffic_speed=1, min_speed=0.0, layout_every=1))
    passed, dist = [], []
    for s in seeds:
        c = Car(road.get_lane_center(1), main.START_Y, 30, 50, "AI", main.MAX_SPEED)
        c.sensor.ray_count = main.RAY_COUNT
        run([c], [NeuralNetwork.clone(brain)], main.make_traffic(road, seed=s))
        passed.append(c.passed)
        dist.append(main.START_Y - c.best_y)
    return st.mean(passed), st.mean(dist)


def train(cfg, seed):
    random.seed(seed)
    apply(cfg)
    brain, saved = NeuralNetwork([main.RAY_COUNT, main.HIDDEN_NODES, 4]), []
    for gen in range(1, GENS + 1):
        apply(cfg)
        cars, brains = main.spawn_generation(road, brain, fresh=(gen == 1))
        run(cars, brains, main.make_traffic(road, seed=seed * 1000 + main.layout_seed(gen)))
        brain = NeuralNetwork.clone(brains[main.best_car_index(cars)])
        if gen % 5 == 0 or gen == GENS:
            saved.append(brain)
    best = max(saved, key=lambda b: evaluate(b, VALID)[0])      # choose on validation roads
    return evaluate(best, TEST)                                 # report on test roads


rows, summary = [], {}
for name, cfg in SETUPS.items():
    res = []
    for s in range(1, SEEDS + 1):
        p, d = train(cfg, s)
        res.append((p, d))
        rows.append([name, s, round(p, 2), round(d)])
        print(f"{name}  seed {s}:  cars overtaken {p:5.1f}   distance {d:6.0f}", flush=True)
    summary[name] = res

print("\n=== RESULT (mean +/- std over seeds, on 10 unseen test roads) ===")
for name, res in summary.items():
    ps, ds = [r[0] for r in res], [r[1] for r in res]
    sd = lambda v: st.stdev(v) if len(v) > 1 else 0.0
    print(f"{name}:  overtaken {st.mean(ps):.1f} +/- {sd(ps):.1f}   distance {st.mean(ds):.0f} +/- {sd(ds):.0f}")

with open("experiment_results.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["setup", "seed", "cars_overtaken", "distance"]); w.writerows(rows)
print("saved experiment_results.csv")

try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(summary)
    means = [st.mean(r[0] for r in summary[n]) for n in names]
    errs  = [st.stdev(r[0] for r in summary[n]) if len(summary[n]) > 1 else 0 for n in names]
    plt.bar(names, means, yerr=errs, capsize=6, color=["#999999", "#2a9d8f"])
    plt.ylabel("traffic cars overtaken per run (unseen roads)")
    plt.title(f"Old vs new fitness rules ({SEEDS} seeds, {GENS} generations)")
    plt.savefig("experiment_chart.png", dpi=150, bbox_inches="tight")
    print("saved experiment_chart.png")
except ImportError:
    print("(install matplotlib to also get a chart: pip install matplotlib)")
