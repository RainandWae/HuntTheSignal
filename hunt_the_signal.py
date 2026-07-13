"""
Hunt the Signal - 10x10 grid search game.

A hidden target tile is picked at random. Standing on a tile reveals a
signal based on Chebyshev distance to the target:

    signal(cell) = max(0, 5 - dist),  dist = max(|dr|, |dc|)

The player moves one tile at a time in 4 directions, and may also teleport
to any landmark: the four corners or the center tile. Every legal move or
teleport costs 1 move and reports a new signal reading.
"""

from collections import deque
import random

GRID_SIZE = 10

# direction index -> (d_row, d_col)
DIRECTIONS = {
    0: (-1, 0),   # N
    1: (0, 1),    # E
    2: (1, 0),    # S
    3: (0, -1),   # W
}

MOVE_COMMANDS = {
    "w": 0,
    "d": 1,
    "s": 2,
    "a": 3,
}

TELEPORTS = {
    "1": (0, 0),
    "2": (0, GRID_SIZE - 1),
    "3": (GRID_SIZE - 1, 0),
    "4": (GRID_SIZE - 1, GRID_SIZE - 1),
    "5": (GRID_SIZE // 2, GRID_SIZE // 2),
}

TELEPORT_LABELS = {
    "1": "top-left",
    "2": "top-right",
    "3": "bottom-left",
    "4": "bottom-right",
    "5": "center",
}


def all_cells(size=GRID_SIZE):
    return [(r, c) for r in range(size) for c in range(size)]


def signal_at(cell, target):
    r, c = cell
    tr, tc = target
    dist = max(abs(r - tr), abs(c - tc))
    return max(0, 5 - dist)


class GridMaster:
    """The hidden game engine. The player sees only signal and movement."""

    def __init__(self, start=(0, 0), target=None, size=GRID_SIZE):
        self.size = size
        self.pos = start
        self.target = target if target else (
            random.randint(0, size - 1), random.randint(0, size - 1)
        )
        self.moves_used = 0

    @property
    def teleport_cells(self):
        return set(TELEPORTS.values())

    def _dist(self, cell):
        r, c = cell
        tr, tc = self.target
        return max(abs(r - tr), abs(c - tc))

    def signal(self):
        return max(0, 5 - self._dist(self.pos))

    def move(self, direction):
        """Move one tile in one of 4 directions. Returns -1 if off-grid."""
        dr, dc = DIRECTIONS[direction]
        r, c = self.pos
        nr, nc = r + dr, c + dc
        if not (0 <= nr < self.size and 0 <= nc < self.size):
            return -1
        self.pos = (nr, nc)
        self.moves_used += 1
        return self.signal()

    def teleport(self, destination):
        """Teleport to a landmark cell. Legal teleports cost 1 move."""
        if destination not in self.teleport_cells:
            return -1
        if destination == self.pos:
            return self.signal()
        self.pos = destination
        self.moves_used += 1
        return self.signal()


def neighbors(cell, size=GRID_SIZE):
    r, c = cell
    for d, (dr, dc) in DIRECTIONS.items():
        nr, nc = r + dr, c + dc
        if 0 <= nr < size and 0 <= nc < size:
            yield (nr, nc), ("move", d)
    for dest in TELEPORTS.values():
        if dest != cell:
            yield dest, ("teleport", dest)


def shortest_path(start, goal, size=GRID_SIZE):
    """Return actions for a shortest path using WASD moves and teleports."""
    if start == goal:
        return []

    queue = deque([start])
    previous = {start: (None, None)}

    while queue:
        cell = queue.popleft()
        for nxt, action in neighbors(cell, size):
            if nxt in previous:
                continue
            previous[nxt] = (cell, action)
            if nxt == goal:
                actions = []
                cursor = goal
                while previous[cursor][0] is not None:
                    cursor, action = previous[cursor]
                    actions.append(action)
                actions.reverse()
                return actions
            queue.append(nxt)

    raise RuntimeError(f"no path from {start} to {goal}")


def shortest_distance(start, goal, size=GRID_SIZE):
    return len(shortest_path(start, goal, size))


def apply_action(master, action):
    action_type, value = action
    if action_type == "move":
        return master.move(value)
    if action_type == "teleport":
        return master.teleport(value)
    raise ValueError(f"unknown action type: {action_type}")


def filter_candidates(candidates, observations):
    return [
        target for target in candidates
        if all(signal_at(cell, target) == sig for cell, sig in observations)
    ]


def choose_probe(current, candidates, size=GRID_SIZE):
    """
    Pick the next sensing tile.

    The score favors probes that split the remaining candidate targets into
    small signal buckets, while still accounting for travel cost. This is much
    faster than walking a DFS maze, especially when teleports can jump to high
    information landmarks.
    """
    best_cell = None
    best_score = None

    for cell in all_cells(size):
        buckets = {}
        for target in candidates:
            sig = signal_at(cell, target)
            buckets[sig] = buckets.get(sig, 0) + 1

        worst_bucket = max(buckets.values())
        expected_bucket = sum(count * count for count in buckets.values()) / len(candidates)
        travel = shortest_distance(current, cell, size)
        target_bonus = -0.25 if cell in candidates else 0
        score = (worst_bucket, expected_bucket, travel + target_bonus)

        if best_score is None or score < best_score:
            best_score = score
            best_cell = cell

    return best_cell


def describe_ai_brain():
    print("AI brain: candidate elimination + information-gain probing")
    print("  1. Treat every grid cell as a possible target.")
    print("  2. After each signal, delete candidates that could not produce that reading.")
    print("  3. Pick the next probe that best splits the remaining candidates into small signal buckets.")
    print("  4. Route to that probe with the shortest WASD/teleport path.")
    print()


def find_target(master: GridMaster) -> tuple:
    """Reference solver using candidate elimination and teleport-aware routing."""
    observations = [(master.pos, master.signal())]
    candidates = filter_candidates(all_cells(master.size), observations)

    while True:
        if master.signal() == 5:
            return master.pos

        if len(candidates) == 1:
            probe = candidates[0]
        else:
            probe = choose_probe(master.pos, candidates, master.size)

        if probe == master.pos:
            # Already sampled this tile. Move toward the most likely target to
            # force a new reading.
            probe = min(candidates, key=lambda cell: shortest_distance(master.pos, cell, master.size))

        for action in shortest_path(master.pos, probe, master.size):
            sig = apply_action(master, action)
            observations.append((master.pos, sig))
            candidates = filter_candidates(candidates, [(master.pos, sig)])
            if sig == 5:
                return master.pos


def play():
    """Human-playable mode."""
    master = GridMaster()
    visited = {master.pos}

    def render():
        print()
        for r in range(master.size):
            row_str = ""
            for c in range(master.size):
                if (r, c) == master.pos:
                    row_str += " P "
                elif (r, c) in visited:
                    row_str += " . "
                else:
                    row_str += " * "
            print(row_str)
        print()

    print("=== Hunt the Signal ===")
    print("Find the hidden tile using as few moves as possible.")
    print("Move: w/a/s/d for up/left/down/right")
    print("Teleport: 1 top-left, 2 top-right, 3 bottom-left, 4 bottom-right, 5 center")
    print("Quit: q\n")

    while True:
        render()
        sig = master.signal()
        print(f"Position: {master.pos}   Signal: {sig}   Moves used: {master.moves_used}")

        if sig == 5:
            print(f"\nFound it in {master.moves_used} moves.")
            break

        cmd = input("Command > ").strip().lower()
        if cmd == "q":
            print(f"\nGiving up. The target was at {master.target}.")
            break

        if cmd in MOVE_COMMANDS:
            result = master.move(MOVE_COMMANDS[cmd])
        elif cmd in TELEPORTS:
            result = master.teleport(TELEPORTS[cmd])
            print(f"Teleported to {TELEPORT_LABELS[cmd]}.")
        else:
            print("Unrecognized command.")
            continue

        if result == -1:
            print("That command is not legal from here.")
        else:
            visited.add(master.pos)


def demo(num_games=8):
    describe_ai_brain()
    print(f"{'target':>10} {'start':>10} {'optimal':>8} {'solver moves':>13}")
    for _ in range(num_games):
        start = (0, 0)
        master = GridMaster(start=start)
        optimal = shortest_distance(start, master.target)
        found = find_target(master)
        assert found == master.target
        print(f"{str(master.target):>10} {str(start):>10} {optimal:>8} {master.moves_used:>13}")


def benchmark():
    describe_ai_brain()
    worst = 0
    total = 0
    cases = []
    for target in all_cells():
        master = GridMaster(start=(0, 0), target=target)
        found = find_target(master)
        assert found == target
        worst = max(worst, master.moves_used)
        total += master.moves_used
        cases.append((master.moves_used, target))
    average = total / (GRID_SIZE * GRID_SIZE)
    print(f"Worst solver moves: {worst}")
    print(f"Average solver moves: {average:.2f}")
    print("Worst cases:")
    for moves, target in sorted(cases, reverse=True)[:10]:
        print(f"  {target}: {moves}")


if __name__ == "__main__":
    choice = input("Play (p), demo (d), or benchmark (b)? [p/d/b] > ").strip().lower()
    if choice == "d":
        demo(8)
    elif choice == "b":
        benchmark()
    else:
        play()
