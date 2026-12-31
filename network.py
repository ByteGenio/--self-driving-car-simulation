import random
import json
import copy


class Level:
    def __init__(self, input_count, output_count):
        self.inputs  = [0.0] * input_count
        self.outputs = [0.0] * output_count
        self.biases  = [0.0] * output_count
        self.weights = [[0.0] * output_count for _ in range(input_count)]
        Level._randomize(self)

    @staticmethod
    def _randomize(level):
        for i in range(len(level.inputs)):
            for j in range(len(level.outputs)):
                level.weights[i][j] = random.uniform(-1, 1)
        for i in range(len(level.outputs)):
            level.biases[i] = random.uniform(-1, 1)

    @staticmethod
    def feed_forward(given_inputs, level):
        for i in range(len(level.inputs)):
            level.inputs[i] = given_inputs[i]
        for i in range(len(level.outputs)):
            total = sum(level.inputs[j] * level.weights[j][i]
                        for j in range(len(level.inputs)))
            level.outputs[i] = 1 if total > level.biases[i] else 0
        return level.outputs


class NeuralNetwork:
    def __init__(self, neuron_counts):
        self.levels = []
        for i in range(len(neuron_counts) - 1):
            self.levels.append(Level(neuron_counts[i], neuron_counts[i + 1]))

    # ── forward pass ──────────────────────────────────────────────────────────
    @staticmethod
    def feed_forward(given_inputs, network):
        outputs = Level.feed_forward(given_inputs, network.levels[0])
        for i in range(1, len(network.levels)):
            outputs = Level.feed_forward(outputs, network.levels[i])
        return outputs

    # ── genetic algorithm helpers ─────────────────────────────────────────────
    @staticmethod
    def mutate(network, amount=0.1):
        """
        Nudge every weight and bias by a random value scaled by `amount`.
        amount=1.0 → fully random (like a new brain)
        amount=0.1 → small perturbations (fine-tuning)
        """
        mutated = copy.deepcopy(network)
        for level in mutated.levels:
            for i in range(len(level.biases)):
                level.biases[i] = _lerp(
                    level.biases[i],
                    random.uniform(-1, 1),
                    amount
                )
            for i in range(len(level.weights)):
                for j in range(len(level.weights[i])):
                    level.weights[i][j] = _lerp(
                        level.weights[i][j],
                        random.uniform(-1, 1),
                        amount
                    )
        return mutated

    @staticmethod
    def clone(network):
        return copy.deepcopy(network)

    # ── persistence ───────────────────────────────────────────────────────────
    @staticmethod
    def save(network, filepath="best_brain.json"):
        data = []
        for level in network.levels:
            data.append({
                "weights": level.weights,
                "biases":  level.biases,
            })
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)
        print(f"[brain] saved → {filepath}")

    @staticmethod
    def load(network, filepath="best_brain.json"):
        try:
            with open(filepath) as f:
                data = json.load(f)
            if len(data) != len(network.levels):
                print("[brain] saved brain has a different shape, ignoring it")
                return False
            for level, saved in zip(network.levels, data):
                w = saved["weights"]
                if len(w) != len(level.weights) or len(w[0]) != len(level.weights[0]):
                    print("[brain] saved brain has a different shape, ignoring it")
                    return False
            for level, saved in zip(network.levels, data):
                level.weights = saved["weights"]
                level.biases  = saved["biases"]
            print(f"[brain] loaded ← {filepath}")
            return True
        except FileNotFoundError:
            print(f"[brain] no saved brain at {filepath}, starting fresh")
            return False


def _lerp(a, b, t):
    return a + (b - a) * t