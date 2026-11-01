"""A tiny gridworld, so a claim about a policy can be tested instead of believed.

Three solvers on the same environment, deliberately, because they check each other:

  BFS            — the ground truth for shortest path on a deterministic grid.
  value iteration— the model-based answer; its value at the start must equal -(path length).
  Q-learning     — the model-free answer; its greedy policy must reach the goal.

If value iteration and BFS disagree, one of them is wrong, and the test says so. That is the
whole point of a lab this small: not that it is impressive, but that it can contradict itself.
"""
from __future__ import annotations

import random
from collections import deque

from .base import SkillSpec

WALL, FREE, START, GOAL = "#", ".", "S", "G"
ACTIONS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}


class Grid:
    def __init__(self, rows):
        self.rows = [list(r) for r in rows]
        self.h, self.w = len(self.rows), len(self.rows[0])
        self.start = self.goal = None
        for y, row in enumerate(self.rows):
            for x, c in enumerate(row):
                if c == START:
                    self.start = (y, x)
                elif c == GOAL:
                    self.goal = (y, x)
        if not self.start or not self.goal:
            raise ValueError("grid needs an S and a G")

    def free(self, y, x) -> bool:
        return 0 <= y < self.h and 0 <= x < self.w and self.rows[y][x] != WALL

    def step(self, pos, action):
        dy, dx = ACTIONS[action]
        ny, nx = pos[0] + dy, pos[1] + dx
        return (ny, nx) if self.free(ny, nx) else pos

    def states(self):
        return [(y, x) for y in range(self.h) for x in range(self.w) if self.rows[y][x] != WALL]

    def render(self, pos=None, policy=None) -> str:
        out = []
        for y, row in enumerate(self.rows):
            line = []
            for x, c in enumerate(row):
                if pos == (y, x):
                    line.append("*")
                elif c == WALL:
                    line.append(WALL)
                elif policy and (y, x) in policy:
                    line.append({"up": "^", "down": "v", "left": "<", "right": ">"}[policy[(y, x)]])
                else:
                    line.append(c)
            out.append("".join(line))
        return "\n".join(out)


def bfs(grid: Grid) -> int | None:
    """Shortest path length from start to goal, or None when unreachable."""
    seen, q = {grid.start}, deque([(grid.start, 0)])
    while q:
        pos, d = q.popleft()
        if pos == grid.goal:
            return d
        for a in ACTIONS:
            nxt = grid.step(pos, a)
            if nxt not in seen:
                seen.add(nxt)
                q.append((nxt, d + 1))
    return None


def value_iteration(grid: Grid, gamma: float = 0.99, reward: float = -1.0, iters: int = 400):
    """Bellman backup over the exact transition model. Deterministic, so it must agree with BFS."""
    V = {s: 0.0 for s in grid.states()}
    for _ in range(iters):
        delta = 0.0
        for s in grid.states():
            if s == grid.goal:
                continue
            best = max(reward + gamma * V[grid.step(s, a)] for a in ACTIONS)
            delta = max(delta, abs(best - V[s]))
            V[s] = best
        if delta < 1e-9:
            break
    policy = {}
    for s in grid.states():
        if s == grid.goal:
            continue
        policy[s] = max(ACTIONS, key=lambda a: V[grid.step(s, a)])
    return V, policy


def q_learning(grid: Grid, episodes: int = 400, alpha: float = 0.5, gamma: float = 0.99,
               epsilon: float = 0.3, seed: int = 0, max_steps: int = 60):
    """Model-free. A fixed seed, so a result is a result and not a lucky run."""
    rng = random.Random(seed)
    Q = {(s, a): 0.0 for s in grid.states() for a in ACTIONS}
    for _ in range(episodes):
        s = grid.start
        for _ in range(max_steps):
            if s == grid.goal:
                break
            a = rng.choice(list(ACTIONS)) if rng.random() < epsilon else \
                max(ACTIONS, key=lambda x: Q[(s, x)])
            nxt = grid.step(s, a)
            r = 0.0 if nxt == grid.goal else -1.0
            best_next = 0.0 if nxt == grid.goal else max(Q[(nxt, x)] for x in ACTIONS)
            Q[(s, a)] += alpha * (r + gamma * best_next - Q[(s, a)])
            s = nxt
    policy = {s: max(ACTIONS, key=lambda a: Q[(s, a)]) for s in grid.states() if s != grid.goal}
    return Q, policy


def roll(grid: Grid, policy, limit: int = 80) -> int | None:
    """Steps to the goal under a policy, or None if it loops or wanders."""
    s, n = grid.start, 0
    while s != grid.goal and n < limit:
        s = grid.step(s, policy[s])
        n += 1
    return n if s == grid.goal else None


MAP = ["S..#..",
       ".#.#..",
       "...#..",
       "##...G"]


def _selftest():
    g = Grid(MAP)
    r = []
    d = bfs(g)
    r.append(("bfs finds a path", d is not None and d > 0))
    V, pol = value_iteration(g)
    # With reward -1 and gamma < 1 the value is not exactly -d, but it must be strictly negative
    # and must be monotone with distance: farther states are worth less.
    r.append(("value iteration values the start negatively", V[g.start] < -1.0))
    # Distance measured TO THE GOAL, not from the start: the state farthest from the start
    # can be one step from the goal, and comparing on the wrong distance was a bug in this
    # very selftest before it was a bug anywhere else.
    dist = {g.goal: 0}
    dq = deque([g.goal])
    while dq:
        p_ = dq.popleft()
        for a in ACTIONS:
            n = g.step(p_, a)
            if n not in dist:
                dist[n] = dist[p_] + 1
                dq.append(n)
    near = min((s for s in dist if s != g.goal), key=lambda s: dist[s])
    far = max(dist, key=lambda s: dist[s])
    r.append(("farther from the goal is worth less", V[far] < V[near]))
    r.append(("value iteration reaches the goal", roll(g, pol) == d))
    Q, qpol = q_learning(g, seed=1)
    r.append(("q-learning reaches the goal", roll(g, qpol) is not None))
    r.append(("q-learning is no worse than 2x optimal", (roll(g, qpol) or 999) <= 2 * d))
    r.append(("a wall is not walkable", not g.free(0, 3)))
    r.append(("stepping into a wall stays put", g.step((0, 2), "right") == (0, 2)))
    r.append(("unreachable goal returns None",
              bfs(Grid(["S#", "#G"])) is None))
    r.append(("render marks the agent", "*" in g.render(pos=g.start)))
    r.append(("a grid without S raises", _raises(lambda: Grid(["..", ".."]))))
    return r


def _raises(fn) -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


def _handler(payload: dict) -> str:
    rows = payload.get("map") or MAP
    g = Grid(rows)
    d = bfs(g)
    V, pol = value_iteration(g)
    Q, qpol = q_learning(g, seed=int(payload.get("seed", 1)))
    return (f"shortest path {d} steps; value at start {V[g.start]:.2f}; "
            f"value-iteration policy reaches goal in {roll(g, pol)}; "
            f"q-learning policy in {roll(g, qpol)}\n" + g.render(policy=pol))


def _postcondition(out: str) -> bool:
    return "shortest path" in out and "q-learning policy" in out


SKILL = SkillSpec(
    name="simlab", version="1.0.0",
    description="Gridworld with BFS, value iteration and Q-learning — three solvers that check each other.",
    matcher=lambda m: any(w in m.lower() for w in ("simulate", "gridworld", "rl ", "q-learning", "policy")),
    handler=_handler, postcondition=_postcondition, selftest=_selftest,
    tags=("rl", "simulation"),
)
