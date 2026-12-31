"""
Neural network visualizer panel drawn with pygame.
Shows every node and weight as coloured lines/circles.
  - Yellow  = positive weight / active node
  - Blue    = negative weight / inactive node
  - Line thickness encodes weight magnitude
"""

import pygame
import math


def draw_network(surface, network, rect):
    """
    Draw `network` inside pygame Rect `rect` on `surface`.
    """
    if not network or not network.levels:
        return

    padding  = 20
    left     = rect.left   + padding
    top      = rect.top    + padding
    width    = rect.width  - 2 * padding
    height   = rect.height - 2 * padding

    levels = network.levels
    n_cols = len(levels) + 1   # one column per layer

    # Collect node values per column
    node_values = [list(levels[0].inputs)]
    for lv in levels:
        node_values.append(list(lv.outputs))

    # X positions of each column
    xs = [left + width * i / (n_cols - 1) for i in range(n_cols)]

    # Compute Y positions for each node in each column
    def node_y(col, idx, total):
        if total == 1:
            return top + height / 2
        return top + height * idx / (total - 1)

    # ── Draw weights (connections) first ─────────────────────────────────────
    for col_idx, lv in enumerate(levels):
        n_in  = len(lv.inputs)
        n_out = len(lv.outputs)
        x_in  = xs[col_idx]
        x_out = xs[col_idx + 1]

        for i in range(n_in):
            y_in = node_y(col_idx, i, n_in)
            for j in range(n_out):
                y_out = node_y(col_idx + 1, j, n_out)
                w = lv.weights[i][j]
                colour = _value_colour(w)
                thickness = max(1, int(abs(w) * 3))
                pygame.draw.line(surface, colour,
                                 (int(x_in),  int(y_in)),
                                 (int(x_out), int(y_out)),
                                 thickness)

    # ── Draw nodes ────────────────────────────────────────────────────────────
    r = 10  # node radius

    for col_idx, values in enumerate(node_values):
        n = len(values)
        x = xs[col_idx]

        for i, val in enumerate(values):
            y = node_y(col_idx, i, n)
            fill   = _value_colour(val)
            border = (255, 255, 255)

            pygame.draw.circle(surface, fill,   (int(x), int(y)), r)
            pygame.draw.circle(surface, border, (int(x), int(y)), r, 2)

            # Draw bias marker on output nodes of each level (not input layer)
            if col_idx > 0:
                bias = levels[col_idx - 1].biases[i]
                b_col = _value_colour(bias)
                pygame.draw.circle(surface, b_col, (int(x), int(y)), r // 2)

    # ── Draw output labels ────────────────────────────────────────────────────
    labels = ["^", "<", ">", "v"]
    font = _get_font()
    last_col  = len(node_values) - 1
    last_lv   = levels[-1]
    n_out     = len(last_lv.outputs)
    x_last    = xs[-1]

    for i, label in enumerate(labels[:n_out]):
        y = node_y(last_col, i, n_out)
        active = last_lv.outputs[i] > 0.5
        colour = (255, 255, 100) if active else (100, 100, 100)
        txt = font.render(label, True, colour)
        surface.blit(txt, (int(x_last) + r + 2, int(y) - txt.get_height() // 2))


_FONT = None


def _get_font():
    global _FONT
    if _FONT is None:
        _FONT = pygame.font.SysFont("Arial", 14, bold=True)
    return _FONT


def _value_colour(value):
    """Map [-1, 1] → colour.  Positive = yellow, negative = blue, zero = black."""
    v = max(-1.0, min(1.0, value))
    if v >= 0:
        r = int(255 * v)
        g = int(255 * v)
        b = 0
    else:
        r = 0
        g = 0
        b = int(255 * -v)
    return (r, g, b)


def draw_chart(surface, rect, history):
    """Line chart of best (yellow) and average (cyan) distance per generation."""
    pygame.draw.rect(surface, (30, 30, 30), rect)
    pygame.draw.rect(surface, (90, 90, 90), rect, 1)
    font = _get_font()
    surface.blit(font.render("Progress per generation", True, (255, 255, 255)), (rect.left + 8, rect.top + 4))
    surface.blit(font.render("best", True, (255, 255, 0)), (rect.left + 8, rect.top + 22))
    surface.blit(font.render("average", True, (0, 220, 255)), (rect.left + 50, rect.top + 22))

    if len(history) < 2:
        surface.blit(font.render("(needs 2 generations)", True, (150, 150, 150)),
                     (rect.left + 8, rect.centery))
        return

    pad_l, pad_r, pad_t, pad_b = 40, 10, 44, 18
    x0, x1 = rect.left + pad_l, rect.right - pad_r
    y0, y1 = rect.top + pad_t, rect.bottom - pad_b
    top = max(max(b for b, _ in history), 1)
    n = len(history)

    def pt(i, v):
        return (x0 + (x1 - x0) * i / (n - 1), y1 - (y1 - y0) * max(v, 0) / top)

    pygame.draw.line(surface, (120, 120, 120), (x0, y1), (x1, y1), 1)
    pygame.draw.line(surface, (120, 120, 120), (x0, y0), (x0, y1), 1)
    small = pygame.font.SysFont("Arial", 11)
    surface.blit(small.render(str(int(top)), True, (170, 170, 170)), (rect.left + 4, y0 - 5))
    surface.blit(small.render("0", True, (170, 170, 170)), (rect.left + 28, y1 - 6))
    surface.blit(small.render("generation", True, (170, 170, 170)), (x0 + 5, y1 + 2))

    pygame.draw.lines(surface, (0, 220, 255), False, [pt(i, a) for i, (_, a) in enumerate(history)], 2)
    pygame.draw.lines(surface, (255, 255, 0), False, [pt(i, b) for i, (b, _) in enumerate(history)], 2)
