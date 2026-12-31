# Self-Driving Car: Neuroevolution with a Genetic Algorithm

A 3-lane road simulation where 100 cars learn to dodge traffic with **no training data**.
Each car has a small neural network ("brain"), and evolution (selection + mutation) improves the brains generation after generation.

![screenshot](assets/screenshot.png)

*Left: the road, the best car and its sensor rays. Right: the live neural network of the best car.*

## How it works

1. **Sensors.** Each car casts 5 rays (150 px long). A ray returns how close the nearest wall or car is (0 to 1).
2. **Brain.** A feed-forward network `5 inputs -> 6 hidden -> 4 outputs`. The outputs are on/off switches: forward, left, right, reverse.
3. **Fitness.** The distance driven forward. A car dies if it hits a wall or traffic, makes no progress for about 4 seconds, or averages less than 1.3 px/frame (see *Why overtaking needs a rule* below).
4. **Evolution.** When all cars are dead (or after 30 s), the best brain is copied 100 times. Every copy is mutated except one exact clone (elitism).
5. **Random roads.** Traffic is randomly generated and the layout changes every 5 generations, so cars must learn to drive, not memorise one road.

## Run it

```bash
pip install -r requirements.txt
python main.py
```

| Key | Action |
|-----|--------|
| `M` | Drive a car yourself with the arrow keys (toggle) |
| `S` | Save the current best brain to `best_brain.json` |
| `R` | Reset: delete the saved brain and start from random |
| `Esc` | Quit |

The best brain is also saved automatically after every generation, and loaded on the next start.
Pressing an arrow key also starts manual mode (your car gets a ring and the label YOU).

### Train faster without a window

```bash
python train.py 5      # train for 5 minutes, then save best_brain.json
```

It saves the brain that drives best on road layouts it has never seen, not just the luckiest one.

### Measure it yourself

```bash
python experiment.py        # old vs new rules, 3 seeds x 40 generations each
```

Prints mean +/- std of cars overtaken on unseen roads and saves `experiment_results.csv` and `experiment_chart.png`.
Put your own measured numbers in this README.

## Why overtaking needs a rule

With plain "distance travelled" as fitness, the cars learned to **tailgate**: staying behind the first traffic
car for the whole 30 s scored about 3,600, and overtaking risked a crash for no extra reward (the best car of
each generation passed 0-1 of ~90 cars). Two changes fixed that:

- traffic is slow (`TRAFFIC_SPEED = 1`) and cars must keep an average speed of `MIN_SPEED = 1.3`, so they have to overtake;
- the live chart shows best/average distance per generation. It drops whenever the road layout changes, because
  the brains are small and don't generalise perfectly yet. Judge learning by the peaks over many generations.

## Project layout

| File | Purpose |
|------|---------|
| `main.py` | Game loop, generations, HUD |
| `car.py` | Car physics, collision, fitness |
| `sensor.py` | Ray casting |
| `network.py` | Neural network, mutation, save/load |
| `road.py`, `controls.py`, `utils.py` | Road drawing, input, geometry helpers |
| `visualizer.py` | Live network diagram and progress chart |
| `train.py` | Headless trainer |
| `experiment.py` | Old-vs-new rules experiment |

## Ideas for next steps

- Evolve the sensor layout too (how many rays does a car really need?)
- Show why each car died (which ray and which output caused the crash)
- Plot best/average fitness per generation
