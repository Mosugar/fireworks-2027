"""Fireworks that write 2027, then "happy new year" in Arabic."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "_engine"))
import numpy as np                                         # noqa: E402
from studio import Glyphs, ease, glow, run, text_cells     # noqa: E402

G = Glyphs(" .'`:-=+*#%@|")
COLS, ROWS = G.cols, G.rows
RAMP = " .:-=+*#%@"
SQUASH = G.cw / G.ch               # cells are taller than wide
FALL = 7.0                         # gravity, in cells per s²
rng = np.random.default_rng(2027)


# ---------- one firework ----------
class Burst:
    def __init__(self, t0, x, y, color, n=240, speed=24, life=1.7,
                 word=None, hold=0.0):
        self.t0, self.life, self.hold = t0, life, hold
        self.c = np.array([x, y], float)
        self.launch = t0 - 1.15
        self.start = np.array([x + rng.uniform(-8, 8), ROWS + 2])
        if word is None:           # a round explosion
            a = rng.uniform(0, 2 * np.pi, n)
            r = speed * rng.uniform(0.05, 1, n) ** 0.6
            self.v = np.stack([np.cos(a), np.sin(a) * SQUASH], -1)
            self.v *= r[:, None]
            self.goal = None
        else:                      # every spark flies to a letter
            ys, xs = np.nonzero(word)
            off = np.stack([xs, ys], -1) - np.array(word.shape[::-1]) / 2
            self.goal = self.c + off
            n = len(off)
        white = rng.random(n) < 0.18
        self.color = np.where(white[:, None], 1.0, np.array(color))
        self.phase = rng.uniform(0, 2 * np.pi, n)

    def sparks(self, tau):
        """Where every spark is, tau seconds after the bang."""
        tau = max(tau, 0.0)
        if self.goal is None:
            spread = (1 - np.exp(-2.4 * tau)) / 2.4
            p = self.c + self.v * spread
            p[:, 1] += 0.5 * FALL * 0.4 * tau ** 2
            fade = 1 - ease(tau, 0.35 * self.life, self.life)
        else:
            k = 1 - (1 - min(tau / 0.75, 1)) ** 3
            p = self.c + (self.goal - self.c) * k
            late = max(tau - self.hold, 0)
            p[:, 1] += 0.5 * FALL * late ** 2
            p[:, 0] += np.sin(self.phase) * late * 3
            fade = 1 - ease(tau, self.hold, self.hold + 1.3)
        twinkle = 0.7 + 0.3 * np.sin(self.phase + tau * 23)
        return p, fade * twinkle

    def rocket(self, t):
        s = (t - self.launch) / (self.t0 - self.launch)
        k = 1 - (1 - s) ** 2
        return self.start + (self.c - self.start) * k


def splat(acc, p, w, color):
    x = np.round(p[..., 0]).astype(int)
    y = np.round(p[..., 1]).astype(int)
    ok = (x >= 0) & (x < COLS) & (y >= 0) & (y < ROWS) & (w > 0.01)
    col = color[ok] if np.ndim(color) == 2 else color
    np.add.at(acc, (y[ok], x[ok]), w[ok, None] * col)


# ---------- the show ----------
GOLD, CYAN = (1.0, 0.78, 0.32), (0.45, 0.85, 1.0)
PALETTE = [(1.0, 0.35, 0.45), (0.5, 1.0, 0.6), (0.75, 0.5, 1.0),
           (1.0, 0.6, 0.25), (0.4, 0.7, 1.0)]
X, TOP = COLS / 2, ROWS * 0.34


def show():
    bursts = []
    for t0 in (0.5, 1.2, 1.9, 5.0, 6.3, 7.4, 11.0, 12.4, 13.6):
        x = rng.choice([rng.uniform(10, 40), rng.uniform(95, 125)])
        if t0 < 2.5:
            x = rng.uniform(15, 120)
        y = rng.uniform(12, 50) if t0 < 2.5 else rng.uniform(62, 75)
        c = PALETTE[rng.integers(len(PALETTE))]
        bursts.append(Burst(t0, x, y, c, n=260, speed=38))
    year = text_cells("2027", "JetBrainsMono-Bold.ttf", 860, G)
    wish = text_cells("سنة سعيدة", "Cairo-Black.ttf", 1000, G)
    bursts.append(Burst(3.6, X, TOP, GOLD, word=year, hold=4.6))
    bursts.append(Burst(9.8, X, TOP, CYAN, word=wish, hold=4.6))
    for t0 in (14.5, 14.75, 15.0, 15.3):
        c = PALETTE[rng.integers(len(PALETTE))]
        bursts.append(Burst(t0, rng.uniform(20, 115),
                            rng.uniform(15, 55), c, n=420, speed=50))
    return bursts


def city():
    """A dark skyline with one minaret."""
    sky = np.zeros((ROWS, COLS), bool)
    lit = np.zeros((ROWS, COLS), bool)
    x = 0
    while x < COLS:
        w, h = rng.integers(6, 15), rng.integers(6, 17)
        sky[ROWS - h:, x:x + w] = True
        room = lit[ROWS - h + 1:, x + 1:x + w - 1]
        room |= rng.random(room.shape) < 0.12
        x += w + rng.integers(0, 3)
    m = int(COLS * 0.78)                    # the minaret
    sky[ROWS - 36:, m:m + 6] = True
    sky[ROWS - 41:ROWS - 36, m + 1:m + 5] = True
    sky[ROWS - 44:ROWS - 41, m + 2:m + 4] = True
    return sky, lit & sky


BURSTS, (SKY, WINDOWS) = show(), city()
STARS = rng.random((ROWS, COLS)) < 0.006
STARS[ROWS - 50:] = False
STAR_PHASE = rng.uniform(0, 6.3, (ROWS, COLS))


def frame(t):
    acc = np.zeros((ROWS, COLS, 3))
    for b in BURSTS:
        if b.launch < t < b.t0:            # rocket going up
            for k in range(6):
                s = t - k * 0.03
                if s > b.launch:
                    p = b.rocket(s)[None]
                    w = np.array([1.2 * (1 - k / 6)])
                    splat(acc, p, w, np.array([1.0, 0.85, 0.6]))
        elif t >= b.t0:                    # sparks, with trails
            for k in range(5):
                tau = t - b.t0 - k * 0.028
                if tau > 0:
                    p, w = b.sparks(tau)
                    splat(acc, p, w * (1 - k / 5) ** 2, b.color)
    level = acc.max(-1)
    flash = min(acc.sum() / 2500, 1)
    idx = np.zeros((ROWS, COLS), int)
    col = np.zeros((ROWS, COLS, 3))

    star = STARS * (0.35 + 0.25 * np.sin(STAR_PHASE + t * 3))
    idx[STARS] = G.ids(".")[0]
    col[STARS] = star[STARS, None] * np.array([0.7, 0.8, 1.0])
    blue = np.array([0.10, 0.13, 0.26]) * (0.8 + 1.6 * flash)
    idx[SKY] = G.ids("#")[0]
    col[SKY] = blue
    idx[WINDOWS] = G.ids(":")[0]
    col[WINDOWS] = np.array([1.0, 0.78, 0.4]) * 0.55

    on = level > 0.04
    idx[on] = G.ramp(level[on] ** 0.6, RAMP)
    tint = acc[on] / level[on, None]
    col[on] = tint * (0.55 + 0.45 * np.minimum(level[on], 1))[:, None]
    return glow(G.render(idx, col), 0.75, 7)


if __name__ == "__main__":
    run(frame, 16, __file__)
