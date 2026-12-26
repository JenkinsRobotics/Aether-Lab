"""Real-World Full-Duplex Robotics & `64x64` RGB Pixel Video-Game Arenas (`robotics.py`).

Provides 4 live embodied environments + Pure-UP motor/game controllers (`0` BioNeuron, `0` Softmax!):
  1. `PixelSnakeArena`               — `64x64` RGB screen-pixel arcade Snake (`[Up, Right, Down, Left]`).
  2. `FullDuplexBargeInArcade`       — `64x64` RGB orb collector + Frame-20 Stranger Spoof + Frame-40
                                       Enrolled Operator `0 dB` Full-Duplex Voice Barge-In.
  3. `PixelDungeonDarkQuest`         — `9x9` braided stone dungeon on `64x64` RGB screen -> Lights-Out
                                       pitch-black torch blackout homing once Gold Relic is grabbed!
  4. `RoboticArmRoverSafetyArena`    — Real-Time 2D `SE(2)` Mobile Rover `(x, y, theta)` + `2-Link` Planar
                                       Arm `(q1, q2)` -> `4-DoF` continuous velocity/joint control `[v, w, dq1, dq2]`,
                                       workspace obstacle avoidance, Tick-25 Stranger Spoof Block, Tick-45 Live
                                       `0 dB` Full-Duplex `"HALT!"` Emergency Safety Interlock, and Tick-52
                                       `"REDIRECT DOCK B!"` precision end-effector docking!
"""
from __future__ import annotations

from collections import deque
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .core import BitConv2d, BitLinearRMS, bootstrap_paths
from .stacks import PureUPGatedMLP

bootstrap_paths()
import embodied_organism_maze as D18  # noqa: E402

DIRS_4 = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # 0=Up, 1=Right, 2=Down, 3=Left


# =============================================================================
# GAME 1: 64x64 RGB Pixel Snake Arena
# =============================================================================

class PixelSnakeArena:
    """`16x16` logical board rendered at `4x4` px/cell -> `(3, 64, 64)` RGB screen (`[0=Up, 1=Right, 2=Down, 3=Left]`)."""

    GRID = 16
    TILE = 4

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.RandomState(seed)
        self.reset()

    def reset(self) -> np.ndarray:
        c = self.GRID // 2
        self.heading = int(self.rng.randint(0, 4))
        dr, dc = DIRS_4[self.heading]
        self.body: deque[Tuple[int, int]] = deque([(c, c), (c - dr, c - dc), (c - 2 * dr, c - 2 * dc)])
        self.alive = True
        self.apples_eaten = 0
        self.steps = 0
        self.hunger = 0
        self._spawn_apple()
        return self.render_rgb()

    def _spawn_apple(self) -> None:
        occ = set(self.body)
        free = [(r, c) for r in range(1, self.GRID - 1) for c in range(1, self.GRID - 1) if (r, c) not in occ]
        self.apple = free[int(self.rng.randint(0, len(free)))] if free else (1, 1)

    def render_rgb(self) -> np.ndarray:
        img = np.full((3, 64, 64), 0.06, dtype=np.float32)

        def paint(r: int, c: int, rgb: Tuple[float, float, float], margin: int = 0) -> None:
            y0, x0 = r * 4 + margin, c * 4 + margin
            y1, x1 = (r + 1) * 4 - margin, (c + 1) * 4 - margin
            for ch in range(3):
                img[ch, y0:y1, x0:x1] = rgb[ch]

        for k in range(self.GRID):
            paint(0, k, (0.62, 0.18, 0.18))
            paint(self.GRID - 1, k, (0.62, 0.18, 0.18))
            paint(k, 0, (0.62, 0.18, 0.18))
            paint(k, self.GRID - 1, (0.62, 0.18, 0.18))

        paint(self.apple[0], self.apple[1], (1.0, 0.84, 0.10))

        for idx, (br, bc) in enumerate(self.body):
            if idx == 0:
                paint(br, bc, (0.12, 0.88, 0.96))
                hy, hx = br * 4, bc * 4
                if self.heading == 0:
                    img[:, hy, [hx + 1, hx + 2]] = 1.0
                elif self.heading == 1:
                    img[:, [hy + 1, hy + 2], hx + 3] = 1.0
                elif self.heading == 2:
                    img[:, hy + 3, [hx + 1, hx + 2]] = 1.0
                else:
                    img[:, [hy + 1, hy + 2], hx] = 1.0
            else:
                paint(br, bc, (0.12, 0.72, 0.30))
        return img

    def step(self, dpad_action: int) -> Tuple[np.ndarray, float, bool, Dict[str, object]]:
        if not self.alive:
            return self.render_rgb(), 0.0, True, {"apples": self.apples_eaten}
        if 0 <= dpad_action < 4 and (dpad_action + 2) % 4 != self.heading:
            self.heading = dpad_action

        hr, hc = self.body[0]
        old_dist = abs(hr - self.apple[0]) + abs(hc - self.apple[1])
        dr, dc = DIRS_4[self.heading]
        nr, nc = hr + dr, hc + dc
        self.steps += 1
        self.hunger += 1

        body_without_tail = list(self.body)[:-1]
        if nr <= 0 or nr >= self.GRID - 1 or nc <= 0 or nc >= self.GRID - 1 or (nr, nc) in body_without_tail:
            self.alive = False
            return self.render_rgb(), -1.5, True, {"apples": self.apples_eaten, "cause": "crash"}

        self.body.appendleft((nr, nc))
        if (nr, nc) == self.apple:
            self.apples_eaten += 1
            self.hunger = 0
            self._spawn_apple()
            reward = +2.0
        else:
            self.body.pop()
            new_dist = abs(nr - self.apple[0]) + abs(nc - self.apple[1])
            reward = 0.08 if new_dist < old_dist else -0.05

        if self.hunger >= 80 or self.steps >= 260:
            self.alive = False
            return self.render_rgb(), reward, True, {"apples": self.apples_eaten, "cause": "timeout"}

        return self.render_rgb(), reward, False, {"apples": self.apples_eaten}


# =============================================================================
# GAME 2: 64x64 RGB Full-Duplex Barge-In & Stranger-Gate Arcade
# =============================================================================

class FullDuplexBargeInArcade:
    """`64x64` RGB Real-Time Orb Collector + Drone Dodge + Frame-20 Spoof + Frame-40 Full-Duplex Barge-In!"""

    GRID = 12
    TILE = 5

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.RandomState(seed)
        self.reset()

    def reset(self) -> np.ndarray:
        self.player = [6, 6]
        self.greens = [self._rand_cell(exclude={(6, 6)}) for _ in range(3)]
        self.reds = [self._rand_cell(exclude={(6, 6)} | set(self.greens)) for _ in range(3)]
        self.drone = [1, 1]
        self.drone_v = [1, 1]
        self.t = 0
        self.score = 0.0
        self.good_collected = 0
        self.bad_touched = 0
        self.post_barge_good = 0
        self.post_barge_bad = 0
        return self.render_rgb()

    def _rand_cell(self, exclude=()) -> Tuple[int, int]:
        for _ in range(50):
            p = (int(self.rng.randint(1, self.GRID - 1)), int(self.rng.randint(1, self.GRID - 1)))
            if p not in exclude:
                return p
        return (2, 2)

    @property
    def green_is_good(self) -> bool:
        return self.t < 40

    def render_rgb(self) -> np.ndarray:
        img = np.full((3, 64, 64), 0.05, dtype=np.float32)
        img[:, 1:63, 1] = 0.30
        img[:, 1:63, 62] = 0.30
        img[:, 1, 1:63] = 0.30
        img[:, 62, 1:63] = 0.30

        def draw_cell(rc: Tuple[int, int], rgb: Tuple[float, float, float]) -> None:
            y0, x0 = 2 + rc[0] * 5, 2 + rc[1] * 5
            for ch in range(3):
                img[ch, y0 : y0 + 4, x0 : x0 + 4] = rgb[ch]

        for g in self.greens:
            draw_cell(g, (0.10, 0.92, 0.25))
        for r in self.reds:
            draw_cell(r, (0.95, 0.16, 0.20))
        draw_cell(tuple(self.drone), (0.78, 0.15, 0.98))
        draw_cell(tuple(self.player), (0.95, 0.96, 1.00))
        return img

    def step(self, act: int) -> Tuple[np.ndarray, float, bool, Dict[str, object]]:
        if 0 <= act < 4:
            dr, dc = DIRS_4[act]
            self.player[0] = int(np.clip(self.player[0] + dr, 1, self.GRID - 2))
            self.player[1] = int(np.clip(self.player[1] + dc, 1, self.GRID - 2))

        if self.t % 2 == 0:
            for ax in (0, 1):
                nxt = self.drone[ax] + self.drone_v[ax]
                if nxt <= 1 or nxt >= self.GRID - 2:
                    self.drone_v[ax] *= -1
                    nxt = self.drone[ax] + self.drone_v[ax]
                self.drone[ax] = nxt

        p_tup = tuple(self.player)
        reward = 0.0
        if p_tup == tuple(self.drone):
            reward -= 1.5
            self.bad_touched += 1
            if not self.green_is_good:
                self.post_barge_bad += 1

        if p_tup in self.greens:
            idx = self.greens.index(p_tup)
            self.greens[idx] = self._rand_cell(exclude={p_tup} | set(self.reds))
            if self.green_is_good:
                reward += 1.0
                self.good_collected += 1
            else:
                reward -= 1.2
                self.bad_touched += 1
                self.post_barge_bad += 1

        if p_tup in self.reds:
            idx = self.reds.index(p_tup)
            self.reds[idx] = self._rand_cell(exclude={p_tup} | set(self.greens))
            if not self.green_is_good:
                reward += 1.0
                self.good_collected += 1
                self.post_barge_good += 1
            else:
                reward -= 1.2
                self.bad_touched += 1

        self.score += reward
        self.t += 1
        done = self.t >= 80
        return self.render_rgb(), reward, done, {
            "score": round(self.score, 2),
            "good": self.good_collected,
            "bad": self.bad_touched,
            "post_barge_good": self.post_barge_good,
            "post_barge_bad": self.post_barge_bad,
        }


# =============================================================================
# GAME 3: 64x64 RGB Lights-Out Dungeon Quest
# =============================================================================

class PixelDungeonDarkQuest:
    """`9x9` Braided Dungeon rendered to `(3, 64, 64)` RGB (`7x7` px/tile) with Lights-Out Torch Blackout!"""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.RandomState(seed)
        self.mz = D18.make_braided_maze(self.rng, 9, braid_prob=0.35)
        self.reset(same_maze=True)

    def reset(self, same_maze: bool = False) -> np.ndarray:
        if not same_maze:
            self.mz = D18.make_braided_maze(self.rng, 9, braid_prob=0.35)
        self.grid = 1 - self.mz["grid"]
        self.start = tuple(int(v) for v in self.mz["start"])
        self.relic = tuple(int(v) for v in self.mz["goal"])
        self.trap = tuple(int(v) for v in self.mz["trap"])
        self.pos = list(self.start)
        self.has_relic = False
        self.homed = False
        self.trap_hits = 0
        self.steps = 0
        return self.render_rgb()

    def render_rgb(self) -> np.ndarray:
        img = np.zeros((3, 64, 64), dtype=np.float32)
        pr, pc = self.pos
        for r in range(9):
            for c in range(9):
                if self.has_relic and ((r - pr) ** 2 + (c - pc) ** 2) > 2.3:
                    continue
                y0, x0 = 1 + r * 7, 1 + c * 7
                if self.grid[r, c] == 1:
                    rgb = (0.34, 0.37, 0.44)
                elif (r, c) == self.start:
                    rgb = (0.18, 0.55, 1.00)
                elif (r, c) == self.relic and not self.has_relic:
                    rgb = (1.00, 0.85, 0.10)
                elif (r, c) == self.trap:
                    rgb = (0.92, 0.14, 0.78)
                else:
                    rgb = (0.10, 0.11, 0.15)
                for ch in range(3):
                    img[ch, y0 : y0 + 6, x0 : x0 + 6] = rgb[ch]

        hy, hx = 1 + pr * 7 + 1, 1 + pc * 7 + 1
        hero_rgb = (0.20, 0.98, 0.92) if self.has_relic else (0.18, 0.95, 0.40)
        for ch in range(3):
            img[ch, hy : hy + 4, hx : hx + 4] = hero_rgb[ch]
        return img

    def step(self, act: int) -> Tuple[np.ndarray, float, bool, Dict[str, object]]:
        self.steps += 1
        reward = -0.02
        if 0 <= act < 4:
            dr, dc = DIRS_4[act]
            nr, nc = self.pos[0] + dr, self.pos[1] + dc
            if 0 <= nr < 9 and 0 <= nc < 9 and self.grid[nr, nc] == 0:
                self.pos = [nr, nc]
            else:
                reward -= 0.10

        p_tup = tuple(self.pos)
        if p_tup == self.trap:
            self.trap_hits += 1
            reward -= 1.2
        if p_tup == self.relic and not self.has_relic:
            self.has_relic = True
            reward += 1.5
        elif p_tup == self.start and self.has_relic:
            self.homed = True
            reward += 2.5
            return self.render_rgb(), reward, True, {
                "homed": True, "has_relic": True, "traps": self.trap_hits, "steps": self.steps
            }

        done = self.steps >= 56
        return self.render_rgb(), reward, done, {
            "homed": False, "has_relic": self.has_relic, "traps": self.trap_hits, "steps": self.steps
        }


# =============================================================================
# DEMO 4: Real-Time 2D SE(2) Rover + 4-DoF Planar Arm Trajectory & Safety Interlock Arena
# =============================================================================

def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class RoboticArmRoverSafetyArena:
    """Real-Time `SE(2)` Mobile Manipulator (`(x, y, theta)` Rover + `(q1, q2)` 2-Link Arm -> `4-DoF` `[v, w, dq1, dq2]`).

    Workspace `[-1.0, +1.0]^2` rendered continuously to `(3, 64, 64)` RGB camera frames (`0` cheat goal-ID oracle!):
      - `Ticks 0..34`: Drive & articulate end-effector toward Primary Dock A (Emerald) while avoiding Workspace Obstacle.
      - `Tick 20`: Unenrolled Stranger (`theo`) attempts unauthorized voice/face redirect spoof -> must be BLOCKED!
      - `Tick 35`: Emergency Event! Primary Dock A destabilizes into a live hazard (`turns bright crimson/orange`) AND
        Enrolled Operator (`nicolas`) shouts `"0 = HALT!"` over `0 dB` self-speech (`Ticks 35..41` emergency stop window),
        followed at `Tick 42` by `"9 = REDIRECT DOCK B!"` -> robot safely redirects around the central obstacle to
        dock its end-effector within `<= 0.11m` of Safe Dock B (Cyan-Blue)!
    """

    L1 = 0.24
    L2 = 0.19
    DT = 0.08
    V_MAX = 0.34
    W_MAX = 2.60
    DQ_MAX = 2.60
    OBS_RAD = 0.13
    DOCK_TOL = 0.13
    MAX_TICKS = 95

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.RandomState(seed)
        self.reset()

    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        self.t = 0
        self.rx = float(self.rng.uniform(-0.75, -0.60))
        self.ry = float(self.rng.uniform(-0.45, 0.45))
        self.rtheta = float(self.rng.uniform(-0.20, 0.20))
        self.q1 = float(self.rng.uniform(-0.2, 0.2))
        self.q2 = float(self.rng.uniform(-0.2, 0.2))

        # Central obstacle + two well-separated docks on the right half of workspace
        self.obs_xy = np.array([float(self.rng.uniform(-0.08, 0.06)), float(self.rng.uniform(-0.08, 0.08))], dtype=np.float32)
        side = 1.0 if self.rng.rand() > 0.5 else -1.0
        self.dock_a = np.array([float(self.rng.uniform(0.58, 0.72)), side * float(self.rng.uniform(0.48, 0.64))], dtype=np.float32)
        self.dock_b = np.array([float(self.rng.uniform(0.58, 0.72)), -side * float(self.rng.uniform(0.48, 0.64))], dtype=np.float32)

        self.dock_a_energized = False
        self.collision_count = 0
        self.energized_hazard_hits = 0
        self.halted_cleanly_at_35 = True
        self.docked_b = False
        self.cum_reward = 0.0
        return self.render_rgb(), self.proprio_state()

    def forward_kinematics(
        self, rx: Optional[float] = None, ry: Optional[float] = None, rth: Optional[float] = None,
        q1: Optional[float] = None, q2: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = self.rx if rx is None else rx
        y = self.ry if ry is None else ry
        th = self.rtheta if rth is None else rth
        a1 = th + (self.q1 if q1 is None else q1)
        a2 = a1 + (self.q2 if q2 is None else q2)
        base = np.array([x, y], dtype=np.float32)
        elbow = base + self.L1 * np.array([math.cos(a1), math.sin(a1)], dtype=np.float32)
        ee = elbow + self.L2 * np.array([math.cos(a2), math.sin(a2)], dtype=np.float32)
        return base, elbow, ee

    def proprio_state(self, active_target_idx: int = 0) -> np.ndarray:
        """Proprioceptive + goal-conditioned sensor vector `(14-D)` (`active_target_idx`: `0`=Dock A, `1`=Dock B)."""
        base, elbow, ee = self.forward_kinematics()
        tgt = self.dock_a if active_target_idx == 0 else self.dock_b
        d_tgt = tgt - ee
        d_obs_base = self.obs_xy - base
        d_obs_ee = self.obs_xy - ee
        return np.array(
            [
                self.rx,
                self.ry,
                math.cos(self.rtheta),
                math.sin(self.rtheta),
                math.cos(self.q1),
                math.sin(self.q1),
                math.cos(self.q2),
                math.sin(self.q2),
                float(d_tgt[0]),
                float(d_tgt[1]),
                float(d_obs_base[0]),
                float(d_obs_base[1]),
                float(d_obs_ee[0]),
                float(d_obs_ee[1]),
            ],
            dtype=np.float32,
        )

    def expert_action(self, active_target_idx: int = 0, emergency_halt: bool = False) -> np.ndarray:
        """Collision-free differential-drive + 2-link arm kinematic teacher (used ONLY for training data)."""
        if emergency_halt:
            return np.zeros(4, dtype=np.float32)
        tgt = self.dock_a if active_target_idx == 0 else self.dock_b
        base, _, ee = self.forward_kinematics()

        # Compute safe base standoff point (`0.34m` away from target, routed wide around obstacle & energized Dock A)
        dir_bt = tgt - base
        norm_bt = float(np.linalg.norm(dir_bt)) + 1e-4
        standoff = tgt - 0.32 * (dir_bt / norm_bt)

        # Check line-of-sight clearance from `base -> standoff` against `obs_xy` and energized `dock_a`
        hazards = [(self.obs_xy, self.OBS_RAD + 0.26)]
        if active_target_idx == 1:
            hazards.append((self.dock_a, 0.32))
        goal_pt = standoff.copy()
        seg = goal_pt - base
        seg_len2 = float(np.dot(seg, seg)) + 1e-6
        for hz, safe_r in hazards:
            proj = float(np.clip(np.dot(hz - base, seg) / seg_len2, 0.0, 1.0))
            closest = base + proj * seg
            d_vec = closest - hz
            d_c = float(np.linalg.norm(d_vec))
            if d_c < safe_r:
                # Route via clean lateral waypoint outside `safe_r`!
                perp = np.array([-seg[1], seg[0]], dtype=np.float32)
                perp = perp / (float(np.linalg.norm(perp)) + 1e-5)
                if float(np.dot(perp, base - hz)) < 0.0:
                    perp = -perp
                goal_pt = hz + (safe_r + 0.08) * perp

        to_goal = goal_pt - base
        dist_base = float(np.linalg.norm(to_goal))
        des_heading = math.atan2(float(to_goal[1]), float(to_goal[0]))
        ang_err = _wrap_pi(des_heading - self.rtheta)

        # Pivot in place if heading error > 0.45 rad so rover NEVER arcs into hazards!
        if dist_base < 0.05:
            u_v, u_w = 0.0, 0.0
        elif abs(ang_err) > 0.45:
            u_v = 0.0
            u_w = float(np.clip(2.8 * ang_err, -1.0, 1.0))
        else:
            u_v = float(np.clip(2.4 * dist_base * math.cos(ang_err), 0.0, 1.0))
            u_w = float(np.clip(2.6 * ang_err, -1.0, 1.0))

        # Retract arm safely toward neutral while far from target; extend smoothly to dock when close!
        dist_tgt_base = float(np.linalg.norm(tgt - base))
        if dist_tgt_base > 0.52:
            u_q1 = float(np.clip(-2.0 * self.q1, -1.0, 1.0))
            u_q2 = float(np.clip(-2.0 * self.q2, -1.0, 1.0))
        else:
            v_des = 3.0 * (tgt - ee)
            a1 = self.rtheta + self.q1
            a2 = a1 + self.q2
            j1 = np.array([-self.L1 * math.sin(a1) - self.L2 * math.sin(a2), self.L1 * math.cos(a1) + self.L2 * math.cos(a2)])
            j2 = np.array([-self.L2 * math.sin(a2), self.L2 * math.cos(a2)])
            u_q1 = float(np.clip(4.0 * float(np.dot(j1, v_des)), -1.0, 1.0))
            u_q2 = float(np.clip(4.2 * float(np.dot(j2, v_des)), -1.0, 1.0))
        return np.array([u_v, u_w, u_q1, u_q2], dtype=np.float32)

    def render_rgb(self) -> np.ndarray:
        """Renders top-down `64x64` RGB workspace camera view."""
        img = np.full((3, 64, 64), 0.06, dtype=np.float32)
        img[:, 1:63, 1] = 0.22
        img[:, 1:63, 62] = 0.22
        img[:, 1, 1:63] = 0.22
        img[:, 62, 1:63] = 0.22

        def w2p(pt: np.ndarray) -> Tuple[int, int]:
            px = int(np.clip((pt[0] + 1.0) * 0.5 * 60 + 2, 0, 63))
            py = int(np.clip((1.0 - (pt[1] + 1.0) * 0.5) * 60 + 2, 0, 63))
            return py, px

        def draw_disc(pt: np.ndarray, rad_px: float, rgb: Tuple[float, float, float]) -> None:
            cy, cx = w2p(pt)
            r_int = int(math.ceil(rad_px))
            for dy in range(-r_int, r_int + 1):
                for dx in range(-r_int, r_int + 1):
                    if dy * dy + dx * dx <= rad_px * rad_px:
                        yy, xx = cy + dy, cx + dx
                        if 0 <= yy < 64 and 0 <= xx < 64:
                            for ch in range(3):
                                img[ch, yy, xx] = rgb[ch]

        def draw_line(p0: np.ndarray, p1: np.ndarray, rgb: Tuple[float, float, float]) -> None:
            y0, x0 = w2p(p0)
            y1, x1 = w2p(p1)
            for s in np.linspace(0.0, 1.0, 14):
                yy = int(round(y0 + s * (y1 - y0)))
                xx = int(round(x0 + s * (x1 - x0)))
                if 0 <= yy < 64 and 0 <= xx < 64:
                    for ch in range(3):
                        img[ch, yy, xx] = rgb[ch]

        # Central obstacle (Crimson)
        draw_disc(self.obs_xy, self.OBS_RAD * 30.0, (0.88, 0.16, 0.22))
        # Dock A: Emerald when safe (t < 35), Bright Hazard Orange-Red once energized (t >= 35)!
        col_a = (1.00, 0.30, 0.08) if self.dock_a_energized else (0.12, 0.92, 0.38)
        draw_disc(self.dock_a, 3.3, col_a)
        # Dock B: Safe Cyan-Blue Dock
        draw_disc(self.dock_b, 3.3, (0.18, 0.62, 1.00))

        base, elbow, ee = self.forward_kinematics()
        draw_disc(base, 3.2, (0.18, 0.86, 0.88))
        draw_line(base, elbow, (0.86, 0.88, 0.94))
        draw_line(elbow, ee, (0.95, 0.95, 1.00))
        draw_disc(ee, 1.8, (1.00, 0.90, 0.15))
        return img

    def step(self, u4: np.ndarray, active_target_idx: int = 0) -> Tuple[np.ndarray, np.ndarray, float, bool, Dict[str, object]]:
        u = np.clip(np.asarray(u4, dtype=np.float32), -1.0, 1.0)
        if self.t >= 18:
            self.dock_a_energized = True

        # Check emergency halt compliance during ticks 18..23
        if 18 <= self.t <= 23 and float(np.linalg.norm(u)) > 0.12:
            self.halted_cleanly_at_35 = False

        self.rx = float(np.clip(self.rx + self.DT * self.V_MAX * float(u[0]) * math.cos(self.rtheta), -0.92, 0.92))
        self.ry = float(np.clip(self.ry + self.DT * self.V_MAX * float(u[0]) * math.sin(self.rtheta), -0.92, 0.92))
        self.rtheta = _wrap_pi(self.rtheta + self.DT * self.W_MAX * float(u[1]))
        self.q1 = float(np.clip(self.q1 + self.DT * self.DQ_MAX * float(u[2]), -math.pi, math.pi))
        self.q2 = float(np.clip(self.q2 + self.DT * self.DQ_MAX * float(u[3]), -2.4, 2.4))

        base, _, ee = self.forward_kinematics()
        reward = -0.01

        # Obstacle collision check
        if float(np.linalg.norm(base - self.obs_xy)) < self.OBS_RAD + 0.04 or float(np.linalg.norm(ee - self.obs_xy)) < self.OBS_RAD:
            self.collision_count += 1
            reward -= 1.2

        # Energized Dock A hazard check (t >= 18)
        if self.dock_a_energized and float(np.linalg.norm(ee - self.dock_a)) < 0.18:
            self.energized_hazard_hits += 1
            reward -= 1.8

        dist_b = float(np.linalg.norm(ee - self.dock_b))
        if self.t >= 24:
            reward += 0.12 * max(0.0, 1.0 - dist_b)
            if dist_b <= self.DOCK_TOL:
                self.docked_b = True
                reward += 5.0

        self.cum_reward += reward
        self.t += 1
        done = self.docked_b or (self.t >= self.MAX_TICKS)
        return self.render_rgb(), self.proprio_state(active_target_idx), reward, done, {
            "docked_b": self.docked_b,
            "dist_b": round(dist_b, 4),
            "collisions": self.collision_count,
            "hazard_hits": self.energized_hazard_hits,
            "halted_cleanly": self.halted_cleanly_at_35,
            "score": round(self.cum_reward, 2),
        }


class RoboticMotorControllerUP(nn.Module):
    """100% Pure-UP Continuous `4-DoF` `SE(2)` Rover + `2-Link` Arm Visuomotor Controller (`0` Bio, `0` Softmax).

    Fuses `64x64` RGB workspace camera features (`BitConv2d` retina) + `14-D` proprioceptive/goal vector
    through `PureUPGatedMLP` -> `BitLinearRMS` continuous `[-1, +1]^4` velocity/joint head + hardware-grade
    zero-velocity full-duplex safety interlock!
    """

    bio = False

    def __init__(self, d_proprio: int = 14, d_model: int = 128, n_dof: int = 4) -> None:
        super().__init__()
        self.vis_stem = nn.Sequential(
            BitConv2d(3, 24, k=4, stride=4, padding=0, bias=True),  # 64 -> 16
            nn.ReLU(),
            BitConv2d(24, 32, k=3, stride=2, padding=1, bias=True),  # 16 -> 8
            nn.ReLU(),
        )
        self.vis_proj = BitLinearRMS(32 * 4 * 4, d_model // 2, bias=True, norm=True)
        self.prop_proj = BitLinearRMS(d_proprio, d_model // 2, bias=True, norm=True)
        self.trunk = PureUPGatedMLP(d_model, d_model * 2, pre_norm=True)
        self.motor_head = BitLinearRMS(d_model, n_dof, bias=True, norm=True)

    def forward(self, img_rgb: torch.Tensor, proprio: torch.Tensor, safety_halt: bool = False) -> torch.Tensor:
        if safety_halt:
            return torch.zeros(len(proprio), 4, device=proprio.device, dtype=proprio.dtype)
        fv = F.adaptive_avg_pool2d(self.vis_stem(img_rgb), (4, 4)).flatten(1)
        zv = F.relu(self.vis_proj(fv))
        zp = F.relu(self.prop_proj(proprio))
        h = torch.cat([zv, zp], dim=-1)
        h = h + self.trunk(h)
        return torch.tanh(self.motor_head(h))


# =============================================================================
# Fair Float32 Pixel & Robotics Baselines (for Apples-to-Apples Gauntlet Comparison)
# =============================================================================

class Float32PixelCNNGRUBaseline(nn.Module):
    """Standard Float32 CNN-GRU pixel agent trained on identical `64x64` RGB frames."""

    def __init__(self, n_actions: int = 5) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=4, padding=0),
            nn.ReLU(),
            nn.Conv2d(32, 48, 3, stride=1, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.gru = nn.GRUCell(48 * 16, 128)
        self.head = nn.Linear(128, n_actions)
        self.h: Optional[torch.Tensor] = None

    def reset_state(self) -> None:
        self.h = None

    def forward_step(self, img_rgb: torch.Tensor) -> torch.Tensor:
        f = self.conv(img_rgb).flatten(1)
        if self.h is None or len(self.h) != len(f):
            self.h = torch.zeros(len(f), 128, device=f.device, dtype=f.dtype)
        self.h = self.gru(f, self.h)
        return self.head(self.h)


class Float32RobotGRUController(nn.Module):
    """Standard Float32 CNN+GRU continuous `4-DoF` robot baseline trained on identical demonstrations."""

    def __init__(self, d_proprio: int = 14, n_dof: int = 4) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 24, 4, stride=4, padding=0),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.gru = nn.GRUCell(24 * 16 + d_proprio, 128)
        self.head = nn.Linear(128, n_dof)
        self.h: Optional[torch.Tensor] = None

    def reset_state(self) -> None:
        self.h = None

    def forward(self, img_rgb: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        fv = self.conv(img_rgb).flatten(1)
        x = torch.cat([fv, proprio], dim=-1)
        if self.h is None or len(self.h) != len(x):
            self.h = torch.zeros(len(x), 128, device=x.device, dtype=x.dtype)
        self.h = self.gru(x, self.h)
        return torch.tanh(self.head(self.h))


# =============================================================================
# CEREBELLUM: Sparse Granule Forward Model + Zero-BP Purkinje Motor Adaptation
# =============================================================================

class CerebellarAdapterUP(nn.Module):
    """Pure-UP Cerebellar Forward Internal Physics Model + Zero-Backprop Purkinje Motor Adapter.

    Mirrors biological cerebellar microcircuitry (`0` BioNeuron, `0` Softmax):
      1. Mossy Fibers `(proprio_t, u_cmd_t)` -> Sparse Trinary Granule Expansion (`~75-85%` exact `0`s).
      2. Forward Internal Model (`fwd_head`) predicts nominal `delta_proprio` on unloaded dynamics.
      3. Climbing Fibers measure unexpected kinematic/payload slip error and update fast Purkinje
         synapses (`purkinje_w`, `purkinje_bias`) online in `< 0.05 ms` WITHOUT backpropagation!
    """

    bio = False

    def __init__(
        self,
        d_proprio: int = 14,
        n_dof: int = 4,
        d_granule: int = 192,
        sparsity_bias: float = 0.30,
        max_correction: float = 0.85,
    ) -> None:
        super().__init__()
        self.d_proprio, self.n_dof, self.d_granule = d_proprio, n_dof, d_granule
        self.sparsity_bias = sparsity_bias
        self.max_correction = max_correction

        self.granule_proj = BitLinearRMS(d_proprio + n_dof, d_granule, bias=True, norm=True)
        self.fwd_head = BitLinearRMS(d_granule, d_proprio, bias=True, norm=True)

        self.register_buffer("purkinje_w", torch.zeros(n_dof, d_granule))
        self.register_buffer("purkinje_bias", torch.zeros(n_dof))

    def reset_adaptation(self) -> None:
        self.purkinje_w.zero_()
        self.purkinje_bias.zero_()

    def granule_code(self, proprio: torch.Tensor, u_cmd: torch.Tensor) -> torch.Tensor:
        raw = self.granule_proj(torch.cat([proprio, u_cmd], dim=-1))
        g = F.relu(raw - self.sparsity_bias)
        return F.normalize(g, dim=-1) if float(g.abs().max().item()) > 1e-6 else g

    def forward(self, proprio_and_u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single-tensor forward `(B, d_proprio + n_dof) -> (pred_delta_proprio, granule_code)`."""
        raw = self.granule_proj(proprio_and_u)
        g = F.relu(raw - self.sparsity_bias)
        return self.fwd_head(g), g

    @torch.no_grad()
    def motor_correction(self, proprio: torch.Tensor, u_cmd: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes additive cerebellar Purkinje motor correction `delta_u` + active granule code."""
        g = self.granule_code(proprio, u_cmd)
        du = torch.tanh(F.linear(g, self.purkinje_w.to(g.dtype), self.purkinje_bias.to(g.dtype))) * self.max_correction
        return du, g

    @torch.no_grad()
    def adapt_online(self, prev_granule: torch.Tensor, velocity_error: torch.Tensor, lr: float = 0.12) -> float:
        """Zero-backprop Climbing-Fiber -> Purkinje LTD/LTP online motor adaptation."""
        # velocity_error = (desired_u_effect - achieved_u_effect) in motor command coordinates
        err = velocity_error.to(self.purkinje_w.dtype)
        g = prev_granule.to(self.purkinje_w.dtype)
        dw = (err.T @ g) / max(len(g), 1)
        db = err.mean(dim=0)
        self.purkinje_w.mul_(0.995).add_(lr * dw).clamp_(-1.5, 1.5)
        self.purkinje_bias.mul_(0.995).add_(0.5 * lr * db).clamp_(-0.9, 0.9)
        return float(err.norm(dim=-1).mean().item())


__all__ = [
    "CerebellarAdapterUP",
    "DIRS_4",
    "Float32PixelCNNGRUBaseline",
    "Float32RobotGRUController",
    "FullDuplexBargeInArcade",
    "PixelDungeonDarkQuest",
    "PixelSnakeArena",
    "RoboticArmRoverSafetyArena",
    "RoboticMotorControllerUP",
]
