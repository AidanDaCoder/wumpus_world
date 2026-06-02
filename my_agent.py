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
_DIR_IDX   = {"N": 0, "E": 1, "S": 2, "W": 3}


class MyAgent(Agent):

    def __init__(self):
        super().__init__()

    def reset(self):
        super().reset()

        self.pos    = (5, 5)    # internal spawn offset so cells south/west of start are reachable
        self.facing = "E"       # starts facing East
        self.start  = (5, 5)   # spawn point, never changes

        self.visited  = set()   # cells entered
        self.walls    = set()   # cells confirmed as walls
        self.frontier = []      # unvisited cells adjacent to visited cells

        self.plan = []          # list of (row,col) positions to travel toward

        self.gold_grabbed = False   # becomes True after agent picks up the gold
        self.state = "EXPLORE"      # EXPLORE = look for gold, RETURN = go to exit

        self.breeze_at      = set() # visited cells where Breeze was sensed
        self.no_breeze_at   = set() # visited cells where no Breeze was sensed
        self.danger         = set() # frontier cells dangerous due to pits or wumpus
        self.confirmed_pits = set() # frontier cells confirmed to be pits
        self.breeze_count   = {}    # maps each frontier cell to how many breeze cells it neighbours

        self.stench_at        = set() # visited cells where Stench was sensed
        self.no_stench_at     = set() # visited cells where no Stench was sensed
        self.wumpus_danger    = set() # frontier cells that possibly contain the Wumpus
        self.wumpus_confirmed = None  # single (row,col) if Wumpus location is proven, else None
        self.wumpus_alive     = True  # becomes False after a Scream is heard
        self.stench_count     = {}    # maps each frontier cell to how many Stench cells it neighbours
        self.arrow_used       = False # only one arrow per cave

        self._enter_cell((5, 5))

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
            # skip cells with negative coordinates since they are outside the cave
            if nr < 0 or nc < 0:
                continue
            if nb not in self.visited and nb not in self.walls and nb not in self.frontier:
                self.frontier.append(nb)

    def _neighbours_of(self, pos):
        # returns all valid positive orthogonal adjacent cells of a cell
        r, c = pos
        return [(r + dr, c + dc) for dr, dc in VECTORS.values()
                if r + dr >= 0 and c + dc >= 0]

    def _forward_pos(self):
        # returns the cell directly ahead without moving
        dr, dc = VECTORS[self.facing]
        return (self.pos[0] + dr, self.pos[1] + dc)

    def _update_danger(self):
        # first, for each breeze cell, any unvisited neighbour could be the pit
        # a cell cannot be a pit if any of its visited neighbours sensed no Breeze (inference)
        pit_safe = {n for cell in self.no_breeze_at
                    for n in self._neighbours_of(cell)
                    if n not in self.visited}
        # any cell that might be the wumpus cannot also be a pit (they never overlap)
        # using the full wumpus_danger set (not just wumpus_confirmed) prevents pit inference
        # from incorrectly confirming the wumpus location as a pit when wumpus isn't confirmed yet
        pit_safe |= self.wumpus_danger
        if self.wumpus_confirmed:
            pit_safe.add(self.wumpus_confirmed)

        candidates = {}
        for b in self.breeze_at:
            cands = {n for n in self._neighbours_of(b)
                     if n not in self.visited and n not in self.walls and n not in pit_safe}
            if cands:
                candidates[b] = cands

        # next, only one cell left possible so it must be the pit or use proof by contradiction
        confirmed_pits = set()
        changed = True
        while changed:
            changed = False
            # if a confirmed pit is adjacent to breeze cell, its breeze is explained so remove it cos there is no need
            for b in list(candidates):
                if any(p in candidates[b] for p in confirmed_pits):
                    del candidates[b]
                    changed = True
    
            # keys = list(candidates.keys())
            # for i in range(len(keys)):
            #     b1 = keys[i]
            #     if b1 not in candidates:
            #         continue
            #     for j in range(i + 1, len(keys)):
            #         b2 = keys[j]
            #         if b2 not in candidates:
            #             continue
            #         s1, s2 = candidates[b1], candidates[b2]
            #         if s1 <= s2:
            #             del candidates[b2]
            #             changed = True
            #         elif s2 <= s1:
            #             del candidates[b1]
            #             changed = True
            #             break
            # only one candidate left so it must be the pit
            for b, cands in candidates.items():
                if len(cands) == 1:
                    pit = next(iter(cands))
                    if pit not in confirmed_pits:
                        confirmed_pits.add(pit)
                        changed = True
            # proof by contradiction: assume cell C is safe and remove it from
            # all candidate sets. if any breeze cell ends up with 0 candidates that is a
            # contradiction so C must be a pit
            for cell in list(self.frontier):
                if cell in confirmed_pits:
                    continue
                temp = {b: cands - {cell} for b, cands in candidates.items()}
                if any(len(c) == 0 for c in temp.values()):
                    confirmed_pits.add(cell)
                    changed = True

        # count how many active breeze cells each frontier cell neighbours
        # higher count = more breeze cells pointing at it = riskier to gamble on
        self.breeze_count = {}
        for cell in self.frontier:
            self.breeze_count[cell] = sum(1 for _, cands in candidates.items() if cell in cands)

        # classify each frontier cell
        self.confirmed_pits = confirmed_pits
        pit_danger = set()
        for cell in self.frontier:
            if cell in confirmed_pits:
                pit_danger.add(cell)
            elif any(cell in cands for cands in candidates.values()):
                pit_danger.add(cell)

        # run wumpus inference then merge pit and wumpus danger into self.danger
        self._update_wumpus_danger()
        self.danger = pit_danger | self.wumpus_danger

    def _update_wumpus_danger(self):
        # if wumpus is dead, then we can reset
        if not self.wumpus_alive:
            self.wumpus_danger = set()
            self.wumpus_confirmed = None
            self.stench_count = {}   # reset
            return

        # uses the same inference logic as pits instead builds sets from Stench cells
        # a cell cannot be the wumpus if any of its visited neighbours sensed no Stench
        wumpus_safe = {n for cell in self.no_stench_at
                       for n in self._neighbours_of(cell)
                       if n not in self.visited}
        # confirmed pit cells cannot also be the wumpus
        wumpus_safe |= self.confirmed_pits

        candidates = {}
        for s in self.stench_at:
            cands = {n for n in self._neighbours_of(s)
                     if n not in self.visited and n not in self.walls and n not in wumpus_safe}
            if cands:
                candidates[s] = cands

        # only one cell left or  proof by contradiction (same as pit logic)
        confirmed = set()
        changed = True
        while changed:
            changed = False
            for s in list(candidates):
                if any(w in candidates[s] for w in confirmed):
                    del candidates[s]
                    changed = True
            # subset subsumption
            keys = list(candidates.keys())
            for i in range(len(keys)):
                s1k = keys[i]
                if s1k not in candidates:
                    continue
                for j in range(i + 1, len(keys)):
                    s2k = keys[j]
                    if s2k not in candidates:
                        continue
                    cs1, cs2 = candidates[s1k], candidates[s2k]
                    if cs1 <= cs2:
                        del candidates[s2k]
                        changed = True
                    elif cs2 <= cs1:
                        del candidates[s1k]
                        changed = True
                        break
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

        self.wumpus_confirmed = next(iter(confirmed)) if len(confirmed) == 1 else None

        # count how many active stench cells each frontier cell neighbours
        self.stench_count = {}
        for cell in self.frontier:
            self.stench_count[cell] = sum(1 for _, cands in candidates.items() if cell in cands)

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
        # only shoot from a stench cell — guarantees the agent is adjacent to the wumpus
        if self.pos not in self.stench_at:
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

    def _gamble_direction_pref(self, cell):
        # tiebreaker for gambling: prefer E > S > W > N
        # east is tried first because of the siege cave
        dr = cell[0] - self.pos[0]
        dc = cell[1] - self.pos[1]
        if dc > 0 and dr == 0: return 0   # East
        if dr < 0 and dc == 0: return 1   # South
        if dc < 0 and dr == 0: return 2   # West
        if dr > 0 and dc == 0: return 3   # North
        return 4

    #helper function for act() to help agent move successfully
    #def _nearest(self, cells):
        # pick the cell closest to current position using Manhattan distance
        # Manhattan distance = how many steps away ignoring walls (row diff + col diff)
        #return min(cells, key=lambda c: abs(c[0] - self.pos[0]) + abs(c[1] - self.pos[1]))


    #easy optimisation
    def _best_turn(self, target_dir):
        # right turns needed mod 4; <=2 means right is shorter (or tied), else left
        right_turns = (_DIR_IDX[target_dir] - _DIR_IDX[self.facing]) % 4
        return "RIGHT" if right_turns <= 2 else "LEFT"

    def _path_to(self, target, allow_danger=False):
        # 11x11 grid — spawn is at (5,5) so agent can reach cells in all directions
        GRID = 11  # spawn at (5,5), max cave 6x6 → max internal coord (10,10) → need 11
        grid = np.full((GRID, GRID), "X", dtype=object)
        # visited cells are always safe to walk through
        for r, c in self.visited:
            if 0 <= r < GRID and 0 <= c < GRID:
                grid[r][c] = 1
        # confirmed pits and the confirmed wumpus are certain death so agent should never route through them
        certain_death = self.confirmed_pits | ({self.wumpus_confirmed} if self.wumpus_confirmed else set())
        # with allow_danger, include unsure frontier cells but still block certain death
        if allow_danger:
            traversable_frontier = [f for f in self.frontier if f not in certain_death]
        else:
            traversable_frontier = [f for f in self.frontier if f not in self.danger]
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
        # work out which direction the agent needs to face to reach next_pos
        dr = next_pos[0] - self.pos[0]
        dc = next_pos[1] - self.pos[1]
        needed = None
        for d, (vr, vc) in VECTORS.items():
            if dr == vr and dc == vc:
                needed = d
                break
        if needed is None:
            # next_pos is not adjacent thus plan is broken so clear it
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

        # grab gold immediately if agent is standing on it
        if senses.get("Glimmer") and not self.gold_grabbed:
            return self.remember_action("GRAB")

        # if aligned with confirmed wumpus, shoot 
        if self.wumpus_confirmed and not self.arrow_used:
            wr, wc = self.wumpus_confirmed
            if self.pos[0] == wr or self.pos[1] == wc:
                action = self._try_shoot()
                if action:
                    return self.remember_action(action)

        # if agent has grabbed gold (or explored everything), head to exit
        if self.state == "RETURN":
            if self.pos == self.start:
                return self.remember_action("EXIT")
            if not self.plan:
                # try safe path first, then try dangerous cells if completely blocked
                path = self._path_to(self.start) or self._path_to(self.start, allow_danger=True)
                if path:
                    self.plan = path
            if self.plan:
                action = self._step_plan()
                if action:
                    return self.remember_action(action)
            return self.remember_action("NO_ACTION")

        # if there is a plan in progress, take the next step
        if self.plan:
            action = self._step_plan()
            if action:
                return self.remember_action(action)
            self.plan = []

        # shoot if the wumpus is confirmed and there are frontier cells
        # that are only blocked by wumpus
        if self.wumpus_confirmed and not self.arrow_used:
            wumpus_only = [c for c in self.frontier
                           if c in self.wumpus_danger and self.breeze_count.get(c, 0) == 0]
            if wumpus_only:
                wr, wc = self.wumpus_confirmed
                align_cells = [v for v in self.visited if v[0] == wr or v[1] == wc]
                if align_cells:
                    # make agent shoot from stench cells as they are adjacent to the wumpus so only direction matters
                    stench_align = [v for v in align_cells if v in self.stench_at]
                    target_pool  = stench_align if stench_align else align_cells
                    target = min(target_pool, key=lambda c: abs(c[0]-self.pos[0]) + abs(c[1]-self.pos[1]))
                    if not self.plan:
                        path = self._path_to(target) or self._path_to(target, allow_danger=True)
                        if path:
                            self.plan = path
                    if self.plan:
                        action = self._step_plan()
                        if action:
                            return self.remember_action(action)
                action = self._try_shoot()
                if action:
                    return self.remember_action(action)

        # explore frontier cells not flagged as dangerous
        safe_frontier = [f for f in self.frontier if f not in self.danger]

        if safe_frontier:
            # sort by distance and try each in order
            # if all safe paths to it are blocked by danger cells, try others too
            for target in sorted(safe_frontier, key=lambda c: abs(c[0]-self.pos[0]) + abs(c[1]-self.pos[1])):
                path = self._path_to(target)
                if path:
                    self.plan = path
                    action = self._step_plan()
                    if action:
                        return self.remember_action(action)
                    break

        # if no safe cells left and if wumpus location is confirmed, navigate to shoot it
        # rather than gambling on the wumpus cell directly
        if self.wumpus_confirmed and not self.arrow_used:
            wr, wc = self.wumpus_confirmed
            # find visited cells in the same row or column as the wumpus to shoot from
            align_cells = [v for v in self.visited if v[0] == wr or v[1] == wc]
            if align_cells:
                # prefer stench cells as they are adjacent to the wumpus so the shot only requires correct direction
                stench_align = [v for v in align_cells if v in self.stench_at]
                target_pool  = stench_align if stench_align else align_cells
                target = min(target_pool, key=lambda c: abs(c[0]-self.pos[0]) + abs(c[1]-self.pos[1]))
                if not self.plan:
                    path = self._path_to(target) or self._path_to(target, allow_danger=True)
                    if path:
                        self.plan = path
                if self.plan:
                    action = self._step_plan()
                    if action:
                        return self.remember_action(action)
            # at an alignment cell so shoot
            action = self._try_shoot()
            if action:
                return self.remember_action(action)

        # if gold not found yet, gamble on a dangerous cell as a last resort
        if not self.gold_grabbed:
            # never enter confirmed pits or the confirmed wumpus location
            deadly = self.confirmed_pits | ({self.wumpus_confirmed} if self.wumpus_confirmed else set())
            risky = sorted(
                [f for f in self.frontier if f not in deadly],
                key=lambda c: (
                    self.breeze_count.get(c, 0) + self.stench_count.get(c, 0),
                    abs(c[0] - self.pos[0]) + abs(c[1] - self.pos[1]),
                    self._gamble_direction_pref(c)
                )
            )
            # try each risky cell in order and if BFS can't reach the best one, try the next
            for target in risky:
                path = self._path_to(target, allow_danger=True)
                if path:
                    self.plan = path
                    action = self._step_plan()
                    if action:
                        return self.remember_action(action)
                    break

        # nothing left to safely explore, head to exit
        self.state = "RETURN"
        return self.remember_action("NO_ACTION")

    def update(self, senses):
        super().update(senses)

        if self.last_action == "FORWARD":
            if senses["Bump"]:
                # the cell ahead is a wall so cannot move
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
                # scream confirms the wumpus is dead so clear all wumpus-related danger
                self.wumpus_alive = False
                self.wumpus_danger = set()
                self.wumpus_confirmed = None
                self.plan = []      # replan now that the Wumpus cell is safe

        # if agent senses scream after successfully shoots the Wumpus
        if senses["Scream"] and self.wumpus_alive:
            self.wumpus_alive = False
            self.wumpus_danger = set()
            self.wumpus_confirmed = None
            self.plan = []

        # record senses at current cell then reclassify all frontier danger
        if senses["Breeze"]:
            self.breeze_at.add(self.pos)
        else:
            # no breeze here means none of this cell's neighbours can be a pit
            self.no_breeze_at.add(self.pos)
        if senses["Stench"]:
            if self.wumpus_alive:
                self.stench_at.add(self.pos)
        elif self.wumpus_alive:
            # no stench here means none of this cell's neighbours can be the wumpus
            self.no_stench_at.add(self.pos)
        self._update_danger()

        # discard plan if any cell in it is now confirmed deadly, or if destination became dangerous
        certain_death = self.confirmed_pits | ({self.wumpus_confirmed} if self.wumpus_confirmed else set())
        if self.plan and any(c in certain_death for c in self.plan):
            self.plan = []
        elif self.plan and self.plan[-1] in self.danger:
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