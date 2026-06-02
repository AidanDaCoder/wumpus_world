import argparse
import numpy as np
from agent import Agent
from console import PygameApp
from utils import load_config
from pathfinder import bfs
from definitions import VECTORS

# directions vector table
TURN_LEFT  = {"N": "W", "W": "S", "S": "E", "E": "N"}
TURN_RIGHT = {"N": "E", "E": "S", "S": "W", "W": "N"}


class MyAgent(Agent):

    def __init__(self):
        super(MyAgent, self).__init__()

    def reset(self):
        super(MyAgent, self).reset()

        self.pos    = (0, 0)    # starts at row 0 col 0
        self.facing = "E"       # starts facing East
        self.start  = (0, 0)   # spawn point, never changes

        self.visited  = set()   # cells entered
        self.walls    = set()   # cells confirmed as walls
        self.frontier = []      # unvisited cells adjacent to visited cells

        self.plan = []          # list of (row,col) positions to travel toward

        self.gold_grabbed = False   # becomes True after agent picks up the gold
        self.state = "EXPLORE"      # EXPLORE = look for gold, RETURN = go home

        self.breeze_at      = set() # visited cells where Breeze was sensed
        self.danger         = set() # frontier cells dangerous due to pits or wumpus
        self.confirmed_pits = set() # frontier cells confirmed to be pits
        self.breeze_count   = {}    # maps each frontier cell to how many breeze cells it neighbours

        self.stench_at        = set() # visited cells where Stench was sensed
        self.wumpus_danger    = set() # frontier cells that possibly contain the wumpus
        self.wumpus_confirmed = None  # single (row,col) if wumpus location is proven, else None
        self.wumpus_alive     = True  # becomes False after a Scream is heard
        self.arrow_used       = False # only one arrow per cave

        self._enter_cell((0, 0))

    def _enter_cell(self, pos):
        # if the cell has already been visited, then the agent doesn't need to evaluate it
        if pos in self.visited:
            return
        # mark as visited and remove from frontier
        self.visited.add(pos)
        self.frontier = [f for f in self.frontier if f != pos]
        # look at all possible neighbours and add the unknown ones to frontier
        r, c = pos
        for dr, dc in VECTORS.values():
            nb = (r + dr, c + dc)
            nr, nc = nb
            # skip cells with negative coordinates — they are outside the cave
            if nr < 0 or nc < 0:
                continue
            if nb not in self.visited and nb not in self.walls and nb not in self.frontier:
                self.frontier.append(nb)

    def _neighbours_of(self, pos):
        # returns all valid positive orthogonal neighbours of a cell
        r, c = pos
        return [(r + dr, c + dc) for dr, dc in VECTORS.values()
                if r + dr >= 0 and c + dc >= 0]

    def _forward_pos(self):
        # returns the cell directly ahead without moving
        dr, dc = VECTORS[self.facing]
        return (self.pos[0] + dr, self.pos[1] + dc)

    def _update_danger(self):
        # step 1: for each breeze cell B, which unvisited neighbours could be the pit
        candidates = {}
        for b in self.breeze_at:
            cands = {n for n in self._neighbours_of(b)
                     if n not in self.visited and n not in self.walls}
            if cands:
                candidates[b] = cands

        # step 2: unit propagation + proof by contradiction, repeat until nothing new found
        confirmed_pits = set()
        changed = True
        while changed:
            changed = False
            # if a confirmed pit is adjacent to breeze cell B, its breeze is explained — remove it
            for b in list(candidates):
                if any(p in candidates[b] for p in confirmed_pits):
                    del candidates[b]
                    changed = True
            # rule 1 — unit propagation: single candidate left means it must be the pit
            for b, cands in candidates.items():
                if len(cands) == 1:
                    pit = next(iter(cands))
                    if pit not in confirmed_pits:
                        confirmed_pits.add(pit)
                        changed = True
            # rule 2 — proof by contradiction: assume cell C is safe and remove it from
            # all candidate sets. if any breeze cell ends up with 0 candidates that is a
            # contradiction (every breeze must have an explanation), so C must be a pit
            for cell in list(self.frontier):
                if cell in confirmed_pits:
                    continue
                temp = {b: cands - {cell} for b, cands in candidates.items()}
                if any(len(c) == 0 for c in temp.values()):
                    confirmed_pits.add(cell)
                    changed = True

        # step 3: count how many active breeze cells each frontier cell neighbours
        # higher count = more breeze cells pointing at it = riskier to gamble on
        self.breeze_count = {}
        for cell in self.frontier:
            self.breeze_count[cell] = sum(1 for _, cands in candidates.items() if cell in cands)

        # step 4: classify each frontier cell based on pit risk only
        self.confirmed_pits = confirmed_pits
        pit_danger = set()
        for cell in self.frontier:
            if cell in confirmed_pits:
                pit_danger.add(cell)
            elif any(cell in cands for cands in candidates.values()):
                pit_danger.add(cell)

        # step 5: run wumpus inference then merge pit and wumpus danger into self.danger
        self._update_wumpus_danger()
        self.danger = pit_danger | self.wumpus_danger

    def _update_wumpus_danger(self):
        # if wumpus is dead, no wumpus danger anywhere
        if not self.wumpus_alive:
            self.wumpus_danger = set()
            self.wumpus_confirmed = None
            return

        # same inference logic as pits — build candidate sets from stench cells
        candidates = {}
        for s in self.stench_at:
            cands = {n for n in self._neighbours_of(s)
                     if n not in self.visited and n not in self.walls}
            if cands:
                candidates[s] = cands

        # unit propagation + proof by contradiction (identical to pit logic)
        confirmed = set()
        changed = True
        while changed:
            changed = False
            for s in list(candidates):
                if any(w in candidates[s] for w in confirmed):
                    del candidates[s]
                    changed = True
            for s, cands in candidates.items():
                if len(cands) == 1:
                    w = next(iter(cands))
                    if w not in confirmed:
                        confirmed.add(w)
                        changed = True
            for cell in list(self.frontier):
                if cell in confirmed:
                    continue
                temp = {s: cands - {cell} for s, cands in candidates.items()}
                if any(len(c) == 0 for c in temp.values()):
                    confirmed.add(cell)
                    changed = True

        # since there is exactly one wumpus, confirmed has at most one cell
        self.wumpus_confirmed = next(iter(confirmed)) if len(confirmed) == 1 else None

        self.wumpus_danger = set()
        for cell in self.frontier:
            if cell in confirmed:
                self.wumpus_danger.add(cell)
            elif any(cell in cands for cands in candidates.values()):
                self.wumpus_danger.add(cell)

    def _try_shoot(self):
        # only shoot if arrow is available and wumpus location is confirmed
        if self.arrow_used or self.wumpus_confirmed is None:
            return None
        wr, wc = self.wumpus_confirmed
        pr, pc = self.pos
        # determine the direction to shoot — agent must be in the same row or column
        if   pr == wr and pc < wc: needed = "E"
        elif pr == wr and pc > wc: needed = "W"
        elif pc == wc and pr < wr: needed = "N"
        elif pc == wc and pr > wr: needed = "S"
        else:
            return None  # not aligned with wumpus, cannot shoot yet
        if self.facing == needed:
            return "SHOOT"
        # turn to face the wumpus first
        turn = self._best_turn(needed)
        self.facing = TURN_LEFT[self.facing] if turn == "LEFT" else TURN_RIGHT[self.facing]
        return turn

    #helper functions for act() to help agent move successfully
    def _nearest(self, cells):
        # pick the cell closest to current position using Manhattan distance
        # Manhattan distance = how many steps away ignoring walls (row diff + col diff)
        return min(cells, key=lambda c: abs(c[0] - self.pos[0]) + abs(c[1] - self.pos[1]))

    def _best_turn(self, target_dir):
        # count left turns needed to reach target_dir
        f, lefts = self.facing, 0
        for _ in range(4):
            f = TURN_LEFT[f]
            lefts += 1
            if f == target_dir:
                break
        # count right turns needed to reach target_dir
        f, rights = self.facing, 0
        for _ in range(4):
            f = TURN_RIGHT[f]
            rights += 1
            if f == target_dir:
                break
        # return whichever direction gets there in fewer turns
        return "LEFT" if lefts <= rights else "RIGHT"

    def _path_to(self, target, allow_danger=False):
        # build a 10x10 grid for BFS: 1 = traversable, 'X' = blocked
        GRID = 10
        grid = np.full((GRID, GRID), "X", dtype=object)
        # visited cells are always safe to walk through
        for r, c in self.visited:
            if 0 <= r < GRID and 0 <= c < GRID:
                grid[r][c] = 1
        # when allow_danger is True, also include dangerous frontier cells
        # so BFS can route through them when the agent decides to gamble
        traversable_frontier = self.frontier if allow_danger else [f for f in self.frontier if f not in self.danger]
        for r, c in traversable_frontier:
            if 0 <= r < GRID and 0 <= c < GRID:
                grid[r][c] = 1
        # always mark the target as traversable so BFS can reach it
        tr, tc = target
        if 0 <= tr < GRID and 0 <= tc < GRID:
            grid[tr][tc] = 1
        return bfs(self.pos, target, (GRID, GRID), grid)

    def _step_plan(self):
        if not self.plan:
            return None
        next_pos = self.plan[0]
        # work out which direction agent needd to face to reach next_pos
        dr = next_pos[0] - self.pos[0]
        dc = next_pos[1] - self.pos[1]
        needed = None
        for d, (vr, vc) in VECTORS.items():
            if dr == vr and dc == vc:
                needed = d
                break
        if needed is None:
            # next_pos is not adjacent thud plan is broken so clear it
            self.plan = []
            return None
        # if not facing the right way, turn towards it
        if self.facing != needed:
            turn = self._best_turn(needed)
            # update facing immediately so turns never fail
            self.facing = TURN_LEFT[self.facing] if turn == "LEFT" else TURN_RIGHT[self.facing]
            return turn
        # already facing correctly so move forward and remove this step from plan
        self.plan.pop(0)
        return "FORWARD"

    def act(self):
        senses = self.last_senses or {}

        # highest priority: grab gold immediately if we are standing on it
        if senses.get("Glimmer") and not self.gold_grabbed:
            return self.remember_action("GRAB")

        # if already aligned with confirmed wumpus, shoot immediately at no extra cost
        if self.wumpus_confirmed and not self.arrow_used:
            wr, wc = self.wumpus_confirmed
            if self.pos[0] == wr or self.pos[1] == wc:
                action = self._try_shoot()
                if action:
                    return self.remember_action(action)

        # if we have grabbed gold (or explored everything), head home and exit
        if self.state == "RETURN":
            if self.pos == self.start:
                return self.remember_action("EXIT")
            if not self.plan:
                # try safe path first, fall back to allowing danger if completely blocked
                path = self._path_to(self.start) or self._path_to(self.start, allow_danger=True)
                if path:
                    self.plan = path
            if self.plan:
                action = self._step_plan()
                if action:
                    return self.remember_action(action)
            return self.remember_action("NO_ACTION")

        # EXPLORE state: if we have a plan in progress, take the next step
        if self.plan:
            action = self._step_plan()
            if action:
                return self.remember_action(action)
            self.plan = []

        # only explore frontier cells not flagged as dangerous
        safe_frontier = [f for f in self.frontier if f not in self.danger]

        if safe_frontier:
            target = self._nearest(safe_frontier)
            path = self._path_to(target)
            if path:
                self.plan = path
                action = self._step_plan()
                if action:
                    return self.remember_action(action)

        # no safe cells left — if wumpus location is confirmed, navigate to shoot it
        # rather than gambling on the wumpus cell directly
        if self.wumpus_confirmed and not self.arrow_used:
            wr, wc = self.wumpus_confirmed
            # find visited cells in the same row or column as the wumpus to shoot from
            align_cells = [v for v in self.visited if v[0] == wr or v[1] == wc]
            if align_cells:
                # go to the closest alignment cell then shoot from there
                target = min(align_cells, key=lambda c: abs(c[0]-self.pos[0]) + abs(c[1]-self.pos[1]))
                if not self.plan:
                    path = self._path_to(target)
                    if path:
                        self.plan = path
                if self.plan:
                    action = self._step_plan()
                    if action:
                        return self.remember_action(action)
            # already at an alignment cell — shoot
            action = self._try_shoot()
            if action:
                return self.remember_action(action)

        # if gold not found yet, gamble on a dangerous cell as a last resort
        if not self.gold_grabbed:
            # never enter confirmed pits or the confirmed wumpus location
            deadly = self.confirmed_pits | ({self.wumpus_confirmed} if self.wumpus_confirmed else set())
            risky = [f for f in self.frontier if f not in deadly]
            if risky:
                # rank by breeze_count ascending — fewer breeze neighbours = less likely a pit
                # use distance as tiebreaker
                target = min(risky, key=lambda c: (
                    self.breeze_count.get(c, 0),
                    abs(c[0] - self.pos[0]) + abs(c[1] - self.pos[1])
                ))
                # allow BFS to route through dangerous cells to reach the target
                path = self._path_to(target, allow_danger=True)
                if path:
                    self.plan = path
                    action = self._step_plan()
                    if action:
                        return self.remember_action(action)

        # nothing left to safely explore, head to exit
        self.state = "RETURN"
        return self.remember_action("NO_ACTION")

    def update(self, senses):
        super(MyAgent, self).update(senses)

        if self.last_action == "FORWARD":
            if senses["Bump"]:
                # the cell ahead is a wall so do not move
                wall_pos = self._forward_pos()
                self.walls.add(wall_pos)
                self.frontier = [f for f in self.frontier if f != wall_pos]
                self.plan = []
            else:
                # successfully moved so update position and expand the map
                self.pos = self._forward_pos()
                self._enter_cell(self.pos)

        elif self.last_action == "GRAB":
            if not senses["Glimmer"]:
                # Glimmer gone means gold was successfully picked up
                self.gold_grabbed = True
                self.state = "RETURN"
                self.plan = []      # clear plan so agent heads to the exit immediately

        elif self.last_action == "SHOOT":
            self.arrow_used = True
            if senses["Scream"]:
                # scream confirms the wumpus is dead — clear all wumpus-related danger
                self.wumpus_alive = False
                self.wumpus_danger = set()
                self.wumpus_confirmed = None
                self.plan = []      # replan now that the wumpus cell is safe

        # scream can arrive on any turn after a shot — handle it wherever it appears
        if senses["Scream"] and self.wumpus_alive:
            self.wumpus_alive = False
            self.wumpus_danger = set()
            self.wumpus_confirmed = None
            self.plan = []

        # record senses at current cell then reclassify all frontier danger
        if senses["Breeze"]:
            self.breeze_at.add(self.pos)
        if senses["Stench"] and self.wumpus_alive:
            self.stench_at.add(self.pos)
        self._update_danger()

        # if the plan's destination just became dangerous, discard it and replan safely
        if self.plan and self.plan[-1] in self.danger:
            self.plan = []

        print(f"pos={self.pos}  facing={self.facing}  state={self.state}  danger={self.danger}  pits={self.confirmed_pits}")

def parse_args():
    """Read command-line options for launching the logic-agent emulator."""
    parser = argparse.ArgumentParser(description="Run Wumpus World with the logic agent.")
    parser.add_argument("--config", default="game_config.yaml", help="YAML config file for game parameters.")
    parser.add_argument("--cave", default="empty", help="Named cave profile from the YAML config.")
    parser.add_argument("--show-window", default="true", help="Override emulator.show_window from the config.")
    parser.add_argument("--seed", help="Override cave.seed from the config with an integer.")
    return parser.parse_args()


def main():
    """Create a MyAgent and launch the pygame emulator in auto-play mode."""
    args = parse_args()

    agent = MyAgent()
    config = load_config(args.config, cave_name=args.cave, show_window=args.show_window, seed=args.seed)
    PygameApp(agent=agent, config=config).run()

if __name__ == "__main__":
    main()