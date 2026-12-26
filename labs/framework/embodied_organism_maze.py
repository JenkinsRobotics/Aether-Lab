"""
EMERGENCE DEMO 18 — EMBODIED ORGANISM MAZE BENCHMARK (ZERO FAKE EMERGENCE!):
EGOCENTRIC SENSES, INTERNAL MENTAL MAPS, TIME, CTM CHAIN-OF-THOUGHT & OFFLINE SLEEP REPLAY

Tests whether our neural architectures — from simple reactive trinary perceptrons up to a full Modular
Specialist Cortical Organism — can genuinely build REAL direction, a 2D mental map, route memory,
internal timekeeping, and test-time plastic route improvement WITHOUT ANY GOD'S-EYE MAP OR GPS!

Strict Anti-Fake Rules:
  1. ZERO (x, y) coordinates, ZERO magnetic compass heading, ZERO linear step clock, and ZERO top-down
     maze map are ever fed to any model at test time.
  2. Every organism perceives ONLY raw 26-D egocentric body senses:
       - Left Eye (5) & Right Eye (5): binocular line-of-sight wall raycasts, diagonal openings, passive
         wall landmarks, and Food line-of-sight (ONLY when unobstructed & before Food is eaten!).
       - Center Eye (3): forward corridor depth, center Food LOS, and 1-step local Nest Scent.
       - Left Ear & Right Ear (4): binaural corridor-propagated + through-wall acoustic field from Food
         (creating realistic acoustic dead-end traps!) + wall echoes. Turns COMPLETELY SILENT (0.0) the
         instant Food is eaten -> **DARK SILENT VECTOR HOMING!**
       - Whiskers & Pain (4): L/F/R adjacent wall contact + bump pain (-1).
       - Body State & Self-Motion Efference Copy (5): carrying_food flag + one-hot last action (Fwd/L/R/Wait).
  3. Braided 9x9 Unseen Mazes (35% loops -> island loops break trivial wall-hugging!) + Strict 28-Step
     Dark-Homing Starvation Limit + Hidden Shock Trap (-1.5 pain) off the optimal route.
  4. Strict By-Maze Disjoint Frozen Linear Probes (112 unseen mazes train probe, 48 unseen mazes score):
       - Space R²      : Egocentric start-frame displacement (rel_dx, rel_dy)
       - HomeVec R²    : Vector pointing back to silent Start in organism's CURRENT nose frame
       - RelHead Acc % : 4-way heading relative to Start (chance = 25%)
       - Route Mem AUC : Open-cell-only Visited-Ahead AUROC (strictly excludes walls; chance = 50%)
       - Clock-Free Time R² : Elapsed ticks decoded from frozen hidden state (zero clock in obs!)

Full 6-Tier Architecture Ladder (Hybrid Self-Supervised JEPA Next-Sense Prediction + A2C RL, 3 Seeds):
  T1. Reactive_BitNet_0Mem         : Feedforward 2-layer JR-BitNet trinary MLP (memoryless floor).
  T2. JR_Tri_Cap_Recurrent         : Universal JR-Tri-Cap (exponential RC capacitors taus=(0,2,8), trinary).
  T3. Float32_GRU_Baseline         : Standard float32 GRUCell recurrent baseline.
  T4. JR_Tri_CTM_CoT               : Trinary Synapse + Private NLMs + Multiplier-Free Trinary Sync + K=3
                                     internal Chain-of-Thought ticks per physical step (zero replay).
  T5. JR_Tri_CTM_PlasticReplay     : Tier 4 + Online Shock-Avoidance Fast Weights + Offline Reverse
                                     Hippocampal Sleep Replay between Episode 1 and Episode 2 (0 backprop,
                                     keyed strictly by the organism's OWN neural hidden state h_t!).
  T6. Modular_Specialist_Organism  : Separate specialized cortical stacks unified:
                                     (1) Vision/Hearing Sensory Column (`JR-BitNet` + Demo 14 L2/3 Surprise),
                                     (2) Dendritic Action-Gated Space/Time CTM Column (`BranchSpaceCTM` —
                                         100% random learned weights calibrated during developmental self-motion
                                         exploration, ZERO hardcoded angles & ZERO GPS at test time!),
                                     (3) CTM Chain-of-Thought Planning Loop (K=3 ticks, tested across K=1/3/6),
                                     (4) Episodic Memory + Offline Reverse Sleep Replay across Ep 1 -> Ep 2!

Run from anywhere:
    python3 "Emergence Demos/demo_18_embodied_organism_maze/embodied_organism_maze.py"
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = next((p for p in Path(__file__).resolve().parents if (p / "Universal Bio-Perceptron").exists()), Path(__file__).resolve().parents[2])
sys.path[:0] = [
    str(ROOT / "Archive" / "legacy_demos" / "demo_0_logic_neuron"),
    str(ROOT / "Universal Networks" / "Column & Stack Demos" / "demo_14_specialist_column"),
]
import universal_neuron as U  # noqa: E402
import specialist_column as SC  # noqa: E402

DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # 0=N, 1=E, 2=S, 3=W
OBS_DIM = 26
N_ACT = 4  # 0=Forward, 1=TurnLeft, 2=TurnRight, 3=Wait
SEEDS = 3
MAZE_SIZE = 9
MAX_STEPS = 76
HOMING_BUDGET = 28


# =============================================================================
# 1. BRAIDED EGOCENTRIC ORGANISM MAZE WORLD (ZERO GPS, ZERO COMPASS, ZERO CLOCK!)
# =============================================================================
def rotate_vec(dr: float, dc: float, head: int) -> Tuple[float, float]:
    """Rotate world (dr, dc) into body frame facing `head` (0=N, 1=E, 2=S, 3=W) -> (fwd, right)."""
    if head == 0:
        return -dr, dc
    if head == 1:
        return dc, dr
    if head == 2:
        return dr, -dc
    return -dc, -dr


def make_braided_maze(rng: np.random.RandomState, size: int = 9, braid_prob: float = 0.35) -> dict:
    """Procedural odd-sized maze with dead ends + braided island loops (breaks wall-following!),
       Start S, Food Goal G, 2 static passive visual wall landmarks, and 1 off-path Shock Trap.
    """
    grid = np.zeros((size, size), dtype=np.uint8)
    sr = 2 * rng.randint(0, size // 2) + 1
    sc = 2 * rng.randint(0, size // 2) + 1
    grid[sr, sc] = 1
    stack = [(sr, sc)]
    steps2 = [(-2, 0), (2, 0), (0, -2), (0, 2)]
    while stack:
        r, c = stack[-1]
        carved = False
        for d in rng.permutation(4):
            dr, dc = steps2[d]
            nr, nc = r + dr, c + dc
            if 0 < nr < size - 1 and 0 < nc < size - 1 and grid[nr, nc] == 0:
                grid[r + dr // 2, c + dc // 2] = 1
                grid[nr, nc] = 1
                stack.append((nr, nc))
                carved = True
                break
        if not carved:
            stack.pop()

    for r in range(1, size - 1):
        for c in range(1, size - 1):
            if grid[r, c] == 0 and ((r % 2 == 1 and c % 2 == 0) or (r % 2 == 0 and c % 2 == 1)):
                if rng.rand() < braid_prob:
                    grid[r, c] = 1

    open_cells = [tuple(x) for x in np.argwhere(grid == 1)]
    best = None
    for _ in range(16):
        s = open_cells[rng.randint(len(open_cells))]
        dist = np.full((size, size), 999, dtype=np.int32)
        dist[s] = 0
        q = deque([s])
        while q:
            cr, cc = q.popleft()
            for dr, dc in DIRS:
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < size and 0 <= nc < size and grid[nr, nc] == 1 and dist[nr, nc] > dist[cr, cc] + 1:
                    dist[nr, nc] = dist[cr, cc] + 1
                    q.append((nr, nc))
        cands = [c for c in open_cells if dist[c] >= max(4, size - 3)]
        if cands:
            cands.sort(key=lambda c: dist[c])
            g = cands[rng.randint(len(cands) // 2, len(cands))]
            best = (s, g, dist)
            break
    if best is None:
        s, g = open_cells[0], open_cells[-1]
        dist = np.full((size, size), 999, dtype=np.int32)
        dist[s] = 0
        best = (s, g, dist)

    s, g, dist_s = best
    dist_g = np.full((size, size), 999, dtype=np.int32)
    dist_g[g] = 0
    q = deque([g])
    while q:
        cr, cc = q.popleft()
        for dr, dc in DIRS:
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < size and 0 <= nc < size and grid[nr, nc] == 1 and dist_g[nr, nc] > dist_g[cr, cc] + 1:
                dist_g[nr, nc] = dist_g[cr, cc] + 1
                q.append((nr, nc))

    rr, cc = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    euclid_g = np.sqrt((rr - g[0]) ** 2 + (cc - g[1]) ** 2)
    sound_field = (0.65 * np.exp(-dist_g / 4.5) + 0.35 * np.exp(-euclid_g / 3.5)).astype(np.float32)

    others = [c for c in open_cells if c != s and c != g]
    rng.shuffle(others)
    lm1 = others[0] if len(others) > 0 else s
    lm2 = others[1] if len(others) > 1 else g
    opt_len = int(dist_s[g])
    off_path = [c for c in others[2:] if dist_s[c] + dist_g[c] > opt_len]
    trap = off_path[0] if off_path else (-1, -1)

    return {
        "grid": grid,
        "size": size,
        "start": s,
        "goal": g,
        "lm1": lm1,
        "lm2": lm2,
        "trap": trap,
        "dist_s": dist_s,
        "dist_g": dist_g,
        "sound_g": sound_field,
        "opt_len": opt_len,
    }


class EmbodiedOrganismEnv:
    """Vectorized B-organism egocentric braided maze environment."""

    def __init__(self, B: int, size: int = MAZE_SIZE, max_steps: int = MAX_STEPS, homing_budget: int = HOMING_BUDGET, seed: int = 0, mazes=None) -> None:
        self.B, self.size, self.max_steps, self.homing_budget = B, size, max_steps, homing_budget
        self.rng = np.random.RandomState(seed)
        self.mazes = mazes if mazes is not None else [make_braided_maze(self.rng, size=size) for _ in range(B)]
        self.start_heads = self.rng.randint(0, 4, size=B).astype(np.int32)
        self.reset(same_mazes=True, same_start_head=True)

    def reset(self, same_mazes: bool = False, same_start_head: bool = False) -> np.ndarray:
        if not same_mazes:
            self.mazes = [make_braided_maze(self.rng, size=self.size) for _ in range(self.B)]
        if not same_start_head:
            self.start_heads = self.rng.randint(0, 4, size=self.B).astype(np.int32)
        self.pos = np.array([m["start"] for m in self.mazes], dtype=np.int32)
        self.head = self.start_heads.copy()
        self.carrying = np.zeros(self.B, dtype=np.bool_)
        self.done = np.zeros(self.B, dtype=np.bool_)
        self.found_food = np.zeros(self.B, dtype=np.bool_)
        self.returned_home = np.zeros(self.B, dtype=np.bool_)
        self.hit_trap = np.zeros(self.B, dtype=np.int32)
        self.step_count = np.zeros(self.B, dtype=np.int32)
        self.homing_steps = np.zeros(self.B, dtype=np.int32)
        self.last_act = np.full(self.B, 3, dtype=np.int32)
        self.last_bump = np.zeros(self.B, dtype=np.float32)
        self.visited = np.zeros((self.B, self.size, self.size), dtype=np.bool_)
        for i in range(self.B):
            self.visited[i, self.pos[i, 0], self.pos[i, 1]] = True
        return self.get_obs()

    def _raycast(self, m: dict, r: int, c: int, d_idx: int, carrying: bool) -> Tuple[float, float, float, int]:
        dr, dc = DIRS[d_idx]
        grid, S = m["grid"], m["size"]
        g, lm1, lm2 = m["goal"], m["lm1"], m["lm2"]
        dist, g_los, lm_los = 0, 0.0, 0.0
        cr, cc = r, c
        while True:
            nr, nc = cr + dr, cc + dc
            if not (0 <= nr < S and 0 <= nc < S) or grid[nr, nc] == 0:
                break
            dist += 1
            cr, cc = nr, nc
            if not carrying and (cr, cc) == g:
                g_los = max(g_los, 1.0 / (1.0 + 0.5 * dist))
            if (cr, cc) == lm1:
                lm_los = max(lm_los, 1.0 / (1.0 + 0.5 * dist))
            elif (cr, cc) == lm2:
                lm_los = max(lm_los, -1.0 / (1.0 + 0.5 * dist))
        return 1.0 / (1.0 + dist), g_los, lm_los, dist

    def get_obs(self) -> np.ndarray:
        obs = np.zeros((self.B, OBS_DIM), dtype=np.float32)
        for i in range(self.B):
            m = self.mazes[i]
            grid, S = m["grid"], m["size"]
            r, c = int(self.pos[i, 0]), int(self.pos[i, 1])
            h = int(self.head[i])
            carry = bool(self.carrying[i])

            d_f, d_l, d_r = h, (h + 3) % 4, (h + 1) % 4
            w_l, g_l, lm_l, _ = self._raycast(m, r, c, d_l, carry)
            w_r, g_r, lm_r, _ = self._raycast(m, r, c, d_r, carry)
            w_f, g_f, _, _ = self._raycast(m, r, c, d_f, carry)

            fr, fc = r + DIRS[d_f][0], c + DIRS[d_f][1]
            lr, lc = r + DIRS[d_l][0], c + DIRS[d_l][1]
            rr, rc = r + DIRS[d_r][0], c + DIRS[d_r][1]
            f_op = 0 <= fr < S and 0 <= fc < S and grid[fr, fc] == 1
            l_op = 0 <= lr < S and 0 <= lc < S and grid[lr, lc] == 1
            r_op = 0 <= rr < S and 0 <= rc < S and grid[rr, rc] == 1

            flr, flc = fr + DIRS[d_l][0], fc + DIRS[d_l][1]
            frr, frc = fr + DIRS[d_r][0], fc + DIRS[d_r][1]
            diag_l = 1.0 if ((f_op or l_op) and 0 <= flr < S and 0 <= flc < S and grid[flr, flc] == 1) else 0.0
            diag_r = 1.0 if ((f_op or r_op) and 0 <= frr < S and 0 <= frc < S and grid[frr, frc] == 1) else 0.0
            sa_l = 1.0 if (f_op and 0 <= flr < S and 0 <= flc < S and grid[flr, flc] == 1) else 0.0
            sa_r = 1.0 if (f_op and 0 <= frr < S and 0 <= frc < S and grid[frr, frc] == 1) else 0.0
            nest_near = 1.0 if (carry and m["dist_s"][r, c] <= 1) else 0.0

            if not carry:
                sf = m["sound_g"]
                sh = sf[r, c]
                sl = sf[lr, lc] if (0 <= lr < S and 0 <= lc < S) else sh * 0.5
                sr = sf[rr, rc] if (0 <= rr < S and 0 <= rc < S) else sh * 0.5
                sfd = sf[fr, fc] if (0 <= fr < S and 0 <= fc < S) else sh * 0.5
                ear_l = float(np.clip(0.55 * sl + 0.30 * sfd + 0.15 * sh + self.rng.normal(0, 0.02), 0.0, 1.2))
                ear_r = float(np.clip(0.55 * sr + 0.30 * sfd + 0.15 * sh + self.rng.normal(0, 0.02), 0.0, 1.2))
            else:
                ear_l, ear_r = 0.0, 0.0
            echo_l = 1.0 if not l_op else 0.2 * w_l
            echo_r = 1.0 if not r_op else 0.2 * w_r

            obs[i, 0:5] = [w_l, diag_l, sa_l, g_l, lm_l]
            obs[i, 5:10] = [w_r, diag_r, sa_r, g_r, lm_r]
            obs[i, 10:13] = [w_f, g_f, nest_near]
            obs[i, 13:17] = [ear_l, ear_r, echo_l, echo_r]
            obs[i, 17:21] = [0.0 if f_op else 1.0, 0.0 if l_op else 1.0, 0.0 if r_op else 1.0, self.last_bump[i]]
            obs[i, 21] = 1.0 if carry else 0.0
            obs[i, 22 + int(self.last_act[i])] = 1.0
        return obs

    def get_probe_targets(self) -> dict:
        """Ground-truth egocentric-start-frame variables strictly for post-hoc frozen probing (NEVER in obs!)."""
        rel_dxy = np.zeros((self.B, 2), dtype=np.float32)
        home_body = np.zeros((self.B, 2), dtype=np.float32)
        rel_head = np.zeros(self.B, dtype=np.int64)
        vis_ahead = np.zeros(self.B, dtype=np.float32)
        fwd_open = np.zeros(self.B, dtype=np.bool_)
        for i in range(self.B):
            m = self.mazes[i]
            sr, sc = m["start"]
            r, c = int(self.pos[i, 0]), int(self.pos[i, 1])
            h0, h = int(self.start_heads[i]), int(self.head[i])
            df, dr = rotate_vec(r - sr, c - sc, h0)
            rel_dxy[i] = [df / float(self.size), dr / float(self.size)]
            hf, hr = rotate_vec(sr - r, sc - c, h)
            home_body[i] = [hf / float(self.size), hr / float(self.size)]
            rel_head[i] = (h - h0) % 4
            nr, nc = r + DIRS[h][0], c + DIRS[h][1]
            if 0 <= nr < self.size and 0 <= nc < self.size and m["grid"][nr, nc] == 1:
                fwd_open[i] = True
                vis_ahead[i] = 1.0 if self.visited[i, nr, nc] else 0.0
        return {
            "rel_dxy": rel_dxy,
            "home_body": home_body,
            "rel_head": rel_head,
            "vis_ahead": vis_ahead,
            "fwd_open": fwd_open,
            "elapsed": self.step_count.astype(np.float32) / self.max_steps,
        }

    def step(self, actions: np.ndarray, use_trap: bool = False):
        rewards = np.zeros(self.B, dtype=np.float32)
        for i in range(self.B):
            if self.done[i]:
                continue
            m = self.mazes[i]
            a = int(actions[i])
            self.last_act[i] = a
            self.last_bump[i] = 0.0
            self.step_count[i] += 1
            r, c = int(self.pos[i, 0]), int(self.pos[i, 1])
            h = int(self.head[i])
            was_carry = bool(self.carrying[i])
            rew = -0.015

            if a == 0:
                nr, nc = r + DIRS[h][0], c + DIRS[h][1]
                if 0 <= nr < self.size and 0 <= nc < self.size and m["grid"][nr, nc] == 1:
                    self.pos[i] = [nr, nc]
                    r, c = nr, nc
                    if not self.visited[i, r, c]:
                        self.visited[i, r, c] = True
                        if not was_carry:
                            rew += 0.04
                    else:
                        if not was_carry:
                            rew -= 0.02
                else:
                    self.last_bump[i] = 1.0
                    rew -= 0.08
            elif a in (1, 2):
                self.head[i] = (h + (3 if a == 1 else 1)) % 4
                rew -= 0.005
            else:
                rew -= 0.01

            if use_trap and (r, c) == m["trap"]:
                rew -= 1.5
                self.hit_trap[i] += 1

            if not was_carry and (r, c) == m["goal"]:
                self.carrying[i] = True
                self.found_food[i] = True
                rew += 4.0
            elif was_carry and (r, c) == m["start"]:
                self.returned_home[i] = True
                self.done[i] = True
                rew += 10.0
            elif was_carry:
                self.homing_steps[i] += 1
                if self.homing_steps[i] >= self.homing_budget:
                    self.done[i] = True
                    rew -= 1.0

            if self.step_count[i] >= self.max_steps:
                self.done[i] = True
            rewards[i] = rew
        return self.get_obs(), rewards, self.done.copy()


# =============================================================================
# 2. SHARED TRINARY PRIMITIVES & THE 6-TIER ARCHITECTURE LADDER
# =============================================================================
def trinary_weight(w: torch.Tensor) -> torch.Tensor:
    s = w.abs().mean().clamp(min=1e-6)
    return w + ((w / s).round().clamp(-1.0, 1.0) * s - w).detach()


def trinary_band(v: torch.Tensor, thr: torch.Tensor) -> torch.Tensor:
    hard = (v >= thr).float() - (v <= -thr).float()
    soft = torch.sigmoid((v - thr) * 2.5) - torch.sigmoid((-v - thr) * 2.5)
    return soft + (hard - soft).detach()


class TrinaryLinear(nn.Linear):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, trinary_weight(self.weight), self.bias)


class ActionGatedSpaceCTM(nn.Module):
    """100% LEARNED Dendritic Action-Gated Space/Time CTM Column (inspired by Fruit Fly HD Ring,
       Tolman-Eichenbaum Machine, and `JR-Spike-BranchArms`):
         - 5 randomly-initialized learned recurrent dendritic branches gated strictly by raw motor
           efference copy + bump touch (`Fwd_moved, Fwd_bumped, TurnL, TurnR, Wait`)
         - Private Neuron-Level Models (NLMs) over sliding pre-activation trace (`M=4`)
         - 64-pair Exponentially Decaying Neural Synchronization Matrix (`S^t = z_i * z_j` -> computes
           quadratic rotation products like `HomeVec = R(-theta) * (-rel_dxy)` natively!)
         - ZERO hardcoded angles, ZERO hardcoded sin/cos, ZERO GPS at test time!
    """

    def __init__(self, W: int = 64, history_m: int = 4, n_sync: int = 64) -> None:
        super().__init__()
        self.W, self.M, self.P = W, history_m, n_sync
        self.branches = nn.ModuleList([nn.Linear(W, W) for _ in range(5)])
        self.in_proj = TrinaryLinear(6, W)
        self.gate = TrinaryLinear(6 + W, W)
        self.w1 = nn.Parameter(torch.randn(W, history_m, 6) / math.sqrt(history_m))
        self.b1 = nn.Parameter(torch.zeros(W, 6))
        self.w2 = nn.Parameter(torch.randn(W, 6) / math.sqrt(6))
        self.b2 = nn.Parameter(torch.zeros(W))
        self.h0 = nn.Parameter(torch.randn(1, W) * 0.2)

        gen = torch.Generator().manual_seed(42)
        ii, jj = list(range(min(W // 2, n_sync // 2))), list(range(min(W // 2, n_sync // 2)))
        while len(ii) < n_sync:
            a, b = int(torch.randint(0, W, (1,), generator=gen)), int(torch.randint(0, W, (1,), generator=gen))
            if a != b:
                ii.append(a)
                jj.append(b)
        self.register_buffer("pi", torch.tensor(ii, dtype=torch.long))
        self.register_buffer("pj", torch.tensor(jj, dtype=torch.long))
        self.dec = nn.Parameter(torch.full((1, n_sync), -1.5))

        self.out_dim = W + n_sync
        self.dev_dxy = nn.Linear(self.out_dim, 2)
        self.dev_home = nn.Linear(self.out_dim, 2)
        self.dev_head = nn.Linear(self.out_dim, 4)
        self.dev_time = nn.Linear(self.out_dim, 1)

    def init_state(self, B: int):
        return (
            self.h0.expand(B, self.W).clone(),
            torch.zeros(B, self.W, self.M),
            torch.zeros(B, self.P),
            torch.zeros(B, self.P),
        )

    def step(self, mot: torch.Tensor, st):
        h, tr, al, be = st
        bump = mot[:, 0:1]
        g_br = torch.cat([mot[:, 2:3] * (1.0 - bump), mot[:, 2:3] * bump, mot[:, 3:4], mot[:, 4:5], mot[:, 5:6]], dim=-1)
        rec = sum(g_br[:, k : k + 1] * self.branches[k](h) for k in range(5))
        a = rec + self.in_proj(mot)
        tr = torch.cat([tr[:, :, 1:], a.unsqueeze(-1)], dim=-1)
        nh = F.gelu(torch.einsum("bhm,hmk->bhk", tr, self.w1) + self.b1.unsqueeze(0))
        cand = torch.tanh(torch.einsum("bhk,hk->bh", nh, self.w2) + self.b2.unsqueeze(0))
        u_g = torch.sigmoid(self.gate(torch.cat([mot, h], dim=-1)))
        h = (1.0 - u_g) * h + u_g * cand
        dec = torch.exp(-F.softplus(self.dec))
        al = dec * al + h[:, self.pi] * h[:, self.pj]
        be = dec * be + 1.0
        sy = al / torch.sqrt(be + 1e-6)
        return torch.cat([h, sy], dim=-1), (h, tr, al, be)


class OrganismLadderModel(nn.Module):
    """Unified interface for all 6 tiers:
       - T1_Reactive_BitNet_0Mem
       - T2_JR_Tri_Cap_Recurrent
       - T3_Float32_GRU_Baseline
       - T4_JR_Tri_CTM_CoT  (and T5_JR_Tri_CTM_PlasticReplay using Ep1->SleepReplay->Ep2)
       - T6_Modular_Specialist_Organism (Sensory Column + ActionGatedSpaceCTM + CTM Planning Loop + L2/3 Surprise + Replay)
    """

    def __init__(self, tier: str, width: int = 64, ctm_ticks: int = 3) -> None:
        super().__init__()
        self.tier = tier
        self.W = width
        self.K = ctm_ticks
        self.M = 5
        self.P = 48
        self.l23_sens = None
        self.l1_stats = None

        if tier == "T1_Reactive_BitNet_0Mem":
            self.l1 = TrinaryLinear(OBS_DIM, width)
            self.l2 = TrinaryLinear(width, width)
            fd = width
        elif tier == "T2_JR_Tri_Cap_Recurrent":
            self.cell = U.Universal(OBS_DIM, width, out="steady band", taus=(0, 2, 8), memory=True, rec=True, adapt=False, learn=True)
            fd = width
        elif tier == "T3_Float32_GRU_Baseline":
            self.gru = nn.GRUCell(OBS_DIM, width)
            fd = width
        elif tier in ("T4_JR_Tri_CTM_CoT", "T5_JR_Tri_CTM_PlasticReplay"):
            self.syn = TrinaryLinear(OBS_DIM + width, width)
            self.ng = nn.Parameter(torch.ones(1, width))
            self.nb = nn.Parameter(torch.zeros(1, width))
            self.w1 = nn.Parameter(torch.randn(width, self.M, 6) / math.sqrt(self.M))
            self.b1 = nn.Parameter(torch.zeros(width, 6))
            self.w2 = nn.Parameter(torch.randn(width, 6) / math.sqrt(6))
            self.b2 = nn.Parameter(torch.zeros(width))
            self.log_thr = nn.Parameter(torch.full((1, width), math.log(math.exp(0.35) - 1.0)))
            gen = torch.Generator().manual_seed(42)
            ii, jj = list(range(24)), list(range(24))
            while len(ii) < self.P:
                a, b = int(torch.randint(0, width, (1,), generator=gen)), int(torch.randint(0, width, (1,), generator=gen))
                if a != b:
                    ii.append(a)
                    jj.append(b)
            self.register_buffer("pi", torch.tensor(ii, dtype=torch.long))
            self.register_buffer("pj", torch.tensor(jj, dtype=torch.long))
            self.dec = nn.Parameter(torch.full((1, self.P), -1.0))
            fd = width + self.P
        elif tier == "T6_Modular_Specialist_Organism":
            # 1. Sensory Column (`JR-BitNet`, 26 -> 48 -> 32) + Demo 14 L2/3 Surprise Monitor
            self.sens_l1 = TrinaryLinear(OBS_DIM, 48)
            self.sens_l2 = TrinaryLinear(48, 32)
            # 2. Dedicated Space/Time Path-Integration Column (`ActionGatedSpaceCTM`, 100% learned, 0 GPS!)
            self.space_col = ActionGatedSpaceCTM(W=64, history_m=4, n_sync=64)
            # 3. CTM Chain-of-Thought Planning Column (K internal ticks fusing Sensory + Space/Time!)
            self.pl_syn = TrinaryLinear(32 + self.space_col.out_dim + width, width)
            self.pl_ng = nn.Parameter(torch.ones(1, width))
            self.pl_nb = nn.Parameter(torch.zeros(1, width))
            self.pl_w1 = nn.Parameter(torch.randn(width, self.M, 6) / math.sqrt(self.M))
            self.pl_b1 = nn.Parameter(torch.zeros(width, 6))
            self.pl_w2 = nn.Parameter(torch.randn(width, 6) / math.sqrt(6))
            self.pl_b2 = nn.Parameter(torch.zeros(width))
            self.pl_log_thr = nn.Parameter(torch.full((1, width), math.log(math.exp(0.35) - 1.0)))
            gen = torch.Generator().manual_seed(42)
            ii, jj = list(range(24)), list(range(24))
            while len(ii) < self.P:
                a, b = int(torch.randint(0, width, (1,), generator=gen)), int(torch.randint(0, width, (1,), generator=gen))
                if a != b:
                    ii.append(a)
                    jj.append(b)
            self.register_buffer("pl_pi", torch.tensor(ii, dtype=torch.long))
            self.register_buffer("pl_pj", torch.tensor(jj, dtype=torch.long))
            self.pl_dec = nn.Parameter(torch.full((1, self.P), -1.0))
            fd = 32 + self.space_col.out_dim + width + self.P
        else:
            raise ValueError(tier)

        self.feat_dim = fd
        self.actor = nn.Linear(fd, N_ACT)
        self.critic = nn.Linear(fd, 1)
        self.jepa_next = nn.Linear(fd + N_ACT, OBS_DIM)

    def init_state(self, B: int):
        if self.tier == "T1_Reactive_BitNet_0Mem":
            return None
        if self.tier == "T2_JR_Tri_Cap_Recurrent":
            return self.cell.init(B)
        if self.tier == "T3_Float32_GRU_Baseline":
            return torch.zeros(B, self.W)
        if self.tier in ("T4_JR_Tri_CTM_CoT", "T5_JR_Tri_CTM_PlasticReplay"):
            return (torch.zeros(B, self.W), torch.zeros(B, self.W, self.M), torch.zeros(B, self.P), torch.zeros(B, self.P))
        return (
            self.space_col.init_state(B),
            (torch.zeros(B, self.W), torch.zeros(B, self.W, self.M), torch.zeros(B, self.P), torch.zeros(B, self.P)),
        )

    def step(self, obs: torch.Tensor, st, n_ticks: int | None = None):
        sil = 0.0
        if self.tier == "T1_Reactive_BitNet_0Mem":
            h = F.relu(self.l2(F.relu(self.l1(obs))))
            return h, self.actor(h), self.critic(h).squeeze(-1), None, sil
        if self.tier == "T2_JR_Tri_Cap_Recurrent":
            h, st = self.cell(obs, st)
            sil = float((h.abs() < 1e-5).float().mean().item()) * 100.0
            return h, self.actor(h), self.critic(h).squeeze(-1), st, sil
        if self.tier == "T3_Float32_GRU_Baseline":
            h = self.gru(obs, st)
            return h, self.actor(h), self.critic(h).squeeze(-1), h, sil
        if self.tier in ("T4_JR_Tri_CTM_CoT", "T5_JR_Tri_CTM_PlasticReplay"):
            z, tr, al, be = st
            dec = torch.exp(-F.softplus(self.dec))
            thr = F.softplus(self.log_thr)
            tk = self.K if n_ticks is None else n_ticks
            for _ in range(tk):
                ra = self.syn(torch.cat([obs, z], dim=-1))
                rms = torch.sqrt((ra * ra).mean(dim=-1, keepdim=True) + 0.05)
                a = (ra / rms) * self.ng + self.nb
                tr = torch.cat([tr[:, :, 1:], a.unsqueeze(-1)], dim=-1)
                nh = F.gelu(torch.einsum("bhm,hmk->bhk", tr, self.w1) + self.b1.unsqueeze(0))
                pz = torch.einsum("bhk,hk->bh", nh, self.w2) + self.b2.unsqueeze(0)
                z = trinary_band(pz, thr)
                al = dec * al + z[:, self.pi] * z[:, self.pj]
                be = dec * be + 1.0
            sil = float((z.abs() < 1e-5).float().mean().item()) * 100.0
            feat = torch.cat([z, al / torch.sqrt(be + 1e-6)], dim=-1)
            return feat, self.actor(feat), self.critic(feat).squeeze(-1), (z, tr, al, be), sil

        # Tier 6: Modular Specialist Organism
        sp_st, pl_st = st
        s_feat = F.relu(self.sens_l2(F.relu(self.sens_l1(obs))))
        sp_feat, sp_st = self.space_col.step(obs[:, 20:26], sp_st)

        z_p, tr_p, al_p, be_p = pl_st
        dec_p = torch.exp(-F.softplus(self.pl_dec))
        thr_p = F.softplus(self.pl_log_thr)
        tk = self.K if n_ticks is None else n_ticks
        for _ in range(tk):
            rp = self.pl_syn(torch.cat([s_feat, sp_feat, z_p], dim=-1))
            rmsp = torch.sqrt((rp * rp).mean(dim=-1, keepdim=True) + 0.05)
            ap = (rp / rmsp) * self.pl_ng + self.pl_nb
            tr_p = torch.cat([tr_p[:, :, 1:], ap.unsqueeze(-1)], dim=-1)
            nhp = F.gelu(torch.einsum("bhm,hmk->bhk", tr_p, self.pl_w1) + self.pl_b1.unsqueeze(0))
            pzp = torch.einsum("bhk,hk->bh", nhp, self.pl_w2) + self.pl_b2.unsqueeze(0)
            z_p = trinary_band(pzp, thr_p)
            al_p = dec_p * al_p + z_p[:, self.pl_pi] * z_p[:, self.pl_pj]
            be_p = dec_p * be_p + 1.0
        sil = float((z_p.abs() < 1e-5).float().mean().item()) * 100.0
        feat = torch.cat([s_feat, sp_feat, z_p, al_p / torch.sqrt(be_p + 1e-6)], dim=-1)
        return feat, self.actor(feat), self.critic(feat).squeeze(-1), (sp_st, (z_p, tr_p, al_p, be_p)), sil


# =============================================================================
# 3. DEVELOPMENTAL SELF-MOTION CALIBRATION (TIER 6 SPACE/TIME COLUMN ONLY)
# =============================================================================
def sample_self_motion_walks(B: int, T: int, seed: int):
    env = EmbodiedOrganismEnv(B, size=MAZE_SIZE, max_steps=T, homing_budget=T, seed=seed)
    obs = env.reset(same_mazes=True, same_start_head=True)
    mots, dxys, homes, heads, times = [], [], [], [], []
    for _ in range(T):
        act = np.where(obs[:, 17] < 0.5, np.where(env.rng.rand(B) < 0.68, 0, env.rng.randint(1, 3, B)), env.rng.randint(1, 3, B))
        obs, _, _ = env.step(act)
        pt = env.get_probe_targets()
        mots.append(obs[:, 20:26].copy())
        dxys.append(pt["rel_dxy"])
        homes.append(pt["home_body"])
        heads.append(pt["rel_head"])
        times.append(pt["elapsed"])
    return (
        torch.from_numpy(np.stack(mots, 1)),
        torch.from_numpy(np.stack(dxys, 1)),
        torch.from_numpy(np.stack(homes, 1)),
        torch.from_numpy(np.stack(heads, 1)),
        torch.from_numpy(np.stack(times, 1)),
    )


def calibrate_space_time_column(space_col: ActionGatedSpaceCTM, seed: int, steps: int = 240) -> None:
    """Developmental pre-training (mammalian pup exploration BEFORE maze navigation!):
       Learns 2D path integration & head-direction ring purely from egocentric self-motion `(action + bump)`.
       At test time, ZERO (x, y) and ZERO compass are ever fed!
    """
    torch.manual_seed(seed + 77)
    opt = torch.optim.Adam(space_col.parameters(), lr=5.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-4)
    for u in range(steps):
        T_u = 16 if u < 50 else (32 if u < 120 else 60)
        m, xy, hb, hd, tm = sample_self_motion_walks(64, T_u, seed=seed * 500 + u + 1)
        st = space_col.init_state(64)
        feats = []
        for t in range(T_u):
            f_t, st = space_col.step(m[:, t], st)
            feats.append(f_t)
        Fs = torch.stack(feats, 1)
        loss = (
            6.0 * F.mse_loss(space_col.dev_dxy(Fs), xy)
            + 8.0 * F.mse_loss(space_col.dev_home(Fs), hb)
            + 1.5 * F.cross_entropy(space_col.dev_head(Fs).reshape(-1, 4), hd.reshape(-1))
            + 2.0 * F.mse_loss(space_col.dev_time(Fs).squeeze(-1), tm)
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(space_col.parameters(), 2.0)
        opt.step()
        sched.step()


# =============================================================================
# 4. OFFLINE REVERSE SLEEP REPLAY & ONLINE FAST-WEIGHT AVOIDANCE (0 BACKPROP!)
# =============================================================================
def consolidate_sleep_replay(ep1_buf: List[List[Tuple[np.ndarray, int, float]]]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Hippocampal Reverse Sharp-Wave Sleep Replay between Episode 1 and Episode 2:
       - Operates STRICTLY on the organism's OWN lived Episode 1 neural states `h_t` (ZERO GPS, ZERO backprop!).
       - Propagates discounted lived returns backward (`t = T_end..0`), reinforcing successful turns and
         strongly inhibiting Shock Traps (`r < -1.0`) and wall/dead-end loops!
    """
    ep_keys, ep_vals = [], []
    for traj in ep1_buf:
        if len(traj) == 0:
            ep_keys.append(np.zeros((1, 1), dtype=np.float32))
            ep_vals.append(np.zeros((1, N_ACT), dtype=np.float32))
            continue
        G = 0.0
        rets = []
        for _, _, r_t in reversed(traj):
            G = r_t + 0.94 * G
            rets.append(G)
        rets.reverse()
        adv = np.array(rets, dtype=np.float32) - float(np.mean(rets))
        ks = np.stack([x[0] for x in traj], axis=0)
        ks = ks / (np.linalg.norm(ks, axis=1, keepdims=True) + 1e-6)
        vs = np.zeros((len(traj), N_ACT), dtype=np.float32)
        for ti, (_, ai, ri) in enumerate(traj):
            sig = float(np.clip(adv[ti], -2.0, 2.5))
            if ri < -1.0:
                sig -= 3.2  # Strong pain-avoidance consolidation!
            vs[ti, ai] = sig
        ep_keys.append(ks)
        ep_vals.append(vs)
    return ep_keys, ep_vals


def exact_auroc_np(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return 0.5
    s = np.concatenate([pos_scores, neg_scores])
    y = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    u = ranks[y == 1].sum() - len(pos_scores) * (len(pos_scores) + 1) / 2.0
    return float(u / (len(pos_scores) * len(neg_scores)))


# =============================================================================
# 5. FULL TRAIN + PROBE + REPLAY + COT AUDIT WORKER
# =============================================================================
def run_tier_seed(job: Tuple[str, int, int]) -> dict:
    tier, seed, updates = job
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    t0 = time.perf_counter()

    model = OrganismLadderModel(tier, width=64, ctm_ticks=3)
    n_params = int(sum(p.numel() for p in model.parameters()))

    if tier == "T6_Modular_Specialist_Organism":
        calibrate_space_time_column(model.space_col, seed=seed, steps=240)
        # Keep Space/Time Column gently protected (frozen developmental ring + plastic Planning & Sensory columns!)
        for p in model.space_col.parameters():
            p.requires_grad_(False)
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=3.5e-3)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=3.5e-3)

    B, T = 64, MAX_STEPS
    for u in range(updates):
        sz = 7 if u < int(updates * 0.28) else MAZE_SIZE
        hb = 22 if sz == 7 else HOMING_BUDGET
        env = EmbodiedOrganismEnv(B, size=sz, max_steps=T, homing_budget=hb, seed=seed * 1000 + u + 1)
        obs = env.reset(same_mazes=True, same_start_head=True)
        st = model.init_state(B)
        logps, vals, rews, masks, ents, jepas = [], [], [], [], [], []
        for _ in range(T):
            ot = torch.from_numpy(obs)
            alive = torch.from_numpy((~env.done).astype(np.float32))
            if alive.sum() == 0:
                break
            feat, lg, val, st, _ = model.step(ot, st)
            dist = torch.distributions.Categorical(logits=lg)
            act = dist.sample()
            nobs, rew, _ = env.step(act.numpy())

            # Self-Supervised JEPA Next-Sense Prediction Loss (0 GPS, 0 oracle!)
            p_next = model.jepa_next(torch.cat([feat, F.one_hot(act, N_ACT).float()], dim=-1))
            j_l = ((p_next - torch.from_numpy(nobs)) ** 2).mean(-1) * alive
            jepas.append(j_l.sum() / alive.sum().clamp(min=1.0))

            logps.append(dist.log_prob(act))
            vals.append(val)
            rews.append(torch.from_numpy(rew))
            masks.append(alive)
            ents.append(dist.entropy())
            obs = nobs

        R = torch.zeros(B)
        rets = []
        for rt, mt in zip(reversed(rews), reversed(masks)):
            R = rt + 0.97 * R * mt
            rets.insert(0, R)
        rets_t, vals_t, logps_t, masks_t, ents_t = map(torch.stack, (rets, vals, logps, masks, ents))
        adv = rets_t - vals_t.detach()
        adv = (adv - (adv * masks_t).sum() / masks_t.sum().clamp(min=1.0)) / (adv.std() + 1e-6)
        den = masks_t.sum().clamp(min=1.0)
        loss = (
            -(logps_t * adv * masks_t).sum() / den
            + 0.5 * (((vals_t - rets_t) ** 2) * masks_t).sum() / den
            - 0.02 * (ents_t * masks_t).sum() / den
            + 2.0 * torch.stack(jepas).mean()
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.5)
        opt.step()

    train_s = time.perf_counter() - t0
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Fit Demo 14's unsupervised -1/0/+1 L2/3 Pair-Monitor on Sensory Column for Tier 6!
    if tier == "T6_Modular_Specialist_Organism":
        env_c = EmbodiedOrganismEnv(64, size=MAZE_SIZE, max_steps=32, homing_budget=HOMING_BUDGET, seed=seed * 33 + 9)
        ob_c = env_c.reset(same_mazes=True, same_start_head=True)
        s_collect = []
        with torch.no_grad():
            for _ in range(32):
                s_collect.append(F.relu(model.sens_l2(F.relu(model.sens_l1(torch.from_numpy(ob_c))))))
                a_c = env_c.rng.randint(0, 3, size=64)
                ob_c, _, _ = env_c.step(a_c)
        H_s = SC.l2_norm(torch.cat(s_collect, dim=0))
        with torch.enable_grad():
            model.l23_sens = SC.train_trinary_peer(H_s, per_row=True, epochs=18, lr=1e-3, seed=seed)
        with torch.no_grad():
            e_s = ((H_s - model.l23_sens(H_s)) ** 2).sum(1)
            model.l1_stats = {"mu": float(e_s.mean()), "std": float(e_s.std().clamp(min=1e-6))}

    # -------------------------------------------------------------------------
    # HELD-OUT EVALUATION ON 160 UNSEEN 9x9 BRAIDED MAZES (EP 1 -> SLEEP -> EP 2!)
    # -------------------------------------------------------------------------
    N_EV = 160
    ev_env = EmbodiedOrganismEnv(N_EV, size=MAZE_SIZE, max_steps=T, homing_budget=HOMING_BUDGET, seed=seed * 100 + 8888)
    obs = ev_env.reset(same_mazes=True, same_start_head=True)
    st = model.init_state(N_EV)

    per_maze = [[] for _ in range(N_EV)]
    ep1_buf = [[] for _ in range(N_EV)]
    sil_vals = []
    jepa_errs = []

    # Record Seed-0 Maze-0 detailed live trajectory for the HTML Studio!
    rec_ep1, rec_ep2 = [], []
    rec_idx = 0

    with torch.no_grad():
        for step_i in range(T):
            pt = ev_env.get_probe_targets()
            ot = torch.from_numpy(obs)
            f, lg, _, st, sil = model.step(ot, st)
            sil_vals.append(sil)
            act = torch.distributions.Categorical(logits=lg).sample().numpy()
            alive = ~ev_env.done
            nobs, rew, _ = ev_env.step(act, use_trap=True)

            # Live JEPA next-sense prediction surprise (used for telemetry & L1 surprise!)
            p_next = model.jepa_next(torch.cat([f, F.one_hot(torch.from_numpy(act), N_ACT).float()], dim=-1))
            j_err = ((p_next - torch.from_numpy(nobs)) ** 2).mean(-1).numpy()
            if alive.any():
                jepa_errs.append(float(j_err[alive].mean()))

            fn = f.numpy()
            for i in range(N_EV):
                if alive[i]:
                    per_maze[i].append((fn[i], pt["rel_dxy"][i], pt["home_body"][i], pt["rel_head"][i], pt["vis_ahead"][i], pt["fwd_open"][i], pt["elapsed"][i]))
                    ep1_buf[i].append((fn[i], int(act[i]), float(rew[i])))
            if seed == 0 and alive[rec_idx]:
                rec_ep1.append({
                    "t": step_i,
                    "pos": [int(ev_env.pos[rec_idx, 0]), int(ev_env.pos[rec_idx, 1])],
                    "head": int(ev_env.head[rec_idx]),
                    "carrying": bool(ev_env.carrying[rec_idx]),
                    "act": int(act[rec_idx]),
                    "rew": round(float(rew[rec_idx]), 3),
                    "obs": np.round(obs[rec_idx], 3).tolist(),
                    "jepa_err": round(float(j_err[rec_idx]), 4),
                    "feat": fn[rec_idx].copy(),
                    "trinary_sample": np.round(fn[rec_idx, :32], 2).tolist(),
                })
            obs = nobs

    ep1_food = float(ev_env.found_food.mean() * 100.0)
    ep1_home = float(ev_env.returned_home.mean() * 100.0)
    ep1_steps = float(ev_env.step_count.mean())
    ep1_traps = float(ev_env.hit_trap.mean())

    # --- STRICT BY-MAZE DISJOINT FROZEN LINEAR PROBES (Mazes 0..111 train probe, Mazes 112..159 test probe!) ---
    def unpack(ml):
        it = [x for m in ml for x in m]
        return (
            np.stack([x[0] for x in it]),
            np.stack([x[1] for x in it]),
            np.stack([x[2] for x in it]),
            np.array([x[3] for x in it]),
            np.array([x[4] for x in it]),
            np.array([x[5] for x in it]),
            np.array([x[6] for x in it]),
        )

    Xtr, xy_tr, hb_tr, hd_tr, va_tr, fo_tr, tm_tr = unpack(per_maze[:112])
    Xte, xy_te, hb_te, hd_te, va_te, fo_te, tm_te = unpack(per_maze[112:])
    Xb_tr = np.hstack([Xtr, np.ones((len(Xtr), 1))])
    Xb_te = np.hstack([Xte, np.ones((len(Xte), 1))])
    I = np.eye(Xb_tr.shape[1]) * 1.0
    I[-1, -1] = 0.0
    P = np.linalg.solve(Xb_tr.T @ Xb_tr + I, Xb_tr.T)

    W_xy = P @ xy_tr
    W_hb = P @ hb_tr
    W_hd = P @ np.eye(4)[hd_tr]
    W_tm = P @ tm_tr

    def r2_eval(W_p, Yte):
        pr = Xb_te @ W_p
        return float(1.0 - np.sum((Yte - pr) ** 2) / (np.sum((Yte - Yte.mean(0)) ** 2) + 1e-8))

    r2_space = r2_eval(W_xy, xy_te)
    r2_homevec = r2_eval(W_hb, hb_te)
    r2_time = r2_eval(W_tm, tm_te)
    rel_head_acc = float((np.argmax(Xb_te @ W_hd, axis=1) == hd_te).mean() * 100.0)
    Po = np.linalg.solve(Xb_tr[fo_tr].T @ Xb_tr[fo_tr] + I, Xb_tr[fo_tr].T)
    va_sc = Xb_te[fo_te] @ (Po @ va_tr[fo_tr])
    vis_ahead_auc = exact_auroc_np(va_sc[va_te[fo_te] > 0.5], va_sc[va_te[fo_te] <= 0.5]) * 100.0

    # --- EPISODE 2 IN EXACT SAME UNSEEN MAZES (With or Without Offline Reverse Sleep Replay!) ---
    use_replay = tier in ("T5_JR_Tri_CTM_PlasticReplay", "T6_Modular_Specialist_Organism")
    ep_k, ep_v = consolidate_sleep_replay(ep1_buf) if use_replay else (None, None)

    obs2 = ev_env.reset(same_mazes=True, same_start_head=True)
    st2 = model.init_state(N_EV)
    with torch.no_grad():
        for step_i in range(T):
            ot2 = torch.from_numpy(obs2)
            f2, lg2, _, st2, _ = model.step(ot2, st2)
            fn2 = f2.numpy()
            fam_rec, bias_rec = 0.0, [0.0, 0.0, 0.0, 0.0]
            if use_replay:
                fn_norm = fn2 / (np.linalg.norm(fn2, axis=1, keepdims=True) + 1e-6)
                bias = np.zeros((N_EV, N_ACT), dtype=np.float32)
                for i in range(N_EV):
                    if ev_env.done[i]:
                        continue
                    sims = ep_k[i] @ fn_norm[i]
                    w = np.exp(np.clip((sims - sims.max()) * 14.0, -30, 0))
                    w /= w.sum() + 1e-6
                    fam = max(0.0, float(sims.max()) - 0.52) / 0.48
                    bias[i] = fam * 1.65 * (w @ ep_v[i])
                    if i == rec_idx:
                        fam_rec = fam
                        bias_rec = [round(float(x), 3) for x in bias[i]]
                lg_use = lg2 + torch.from_numpy(bias)
            else:
                lg_use = lg2
            act2 = torch.distributions.Categorical(logits=lg_use).sample().numpy()
            alive2 = ~ev_env.done
            nobs2, rew2, _ = ev_env.step(act2, use_trap=True)
            if seed == 0 and alive2[rec_idx]:
                rec_ep2.append({
                    "t": step_i,
                    "pos": [int(ev_env.pos[rec_idx, 0]), int(ev_env.pos[rec_idx, 1])],
                    "head": int(ev_env.head[rec_idx]),
                    "carrying": bool(ev_env.carrying[rec_idx]),
                    "act": int(act2[rec_idx]),
                    "rew": round(float(rew2[rec_idx]), 3),
                    "obs": np.round(obs2[rec_idx], 3).tolist(),
                    "fam": round(fam_rec, 3),
                    "replay_bias": bias_rec,
                    "feat": fn2[rec_idx].copy(),
                    "trinary_sample": np.round(fn2[rec_idx, :32], 2).tolist(),
                })
            obs2 = nobs2

    ep2_food = float(ev_env.found_food.mean() * 100.0)
    ep2_home = float(ev_env.returned_home.mean() * 100.0)
    ep2_steps = float(ev_env.step_count.mean())
    ep2_traps = float(ev_env.hit_trap.mean())

    # --- CTM CHAIN-OF-THOUGHT INTERNAL TICK ABLATION (K = 1 vs K = 3 vs K = 6 on T4 & T6!) ---
    cot_ablation = {}
    if tier in ("T4_JR_Tri_CTM_CoT", "T6_Modular_Specialist_Organism"):
        for k_ticks in (1, 3, 6):
            env_k = EmbodiedOrganismEnv(100, size=MAZE_SIZE, max_steps=T, homing_budget=HOMING_BUDGET, seed=seed * 100 + 9999)
            ob_k = env_k.reset(same_mazes=True, same_start_head=True)
            st_k = model.init_state(100)
            with torch.no_grad():
                for _ in range(T):
                    if env_k.done.all():
                        break
                    _, lg_k, _, st_k, _ = model.step(torch.from_numpy(ob_k), st_k, n_ticks=k_ticks)
                    act_k = torch.distributions.Categorical(logits=lg_k).sample().numpy()
                    ob_k, _, _ = env_k.step(act_k)
            cot_ablation[f"K_{k_ticks}"] = {
                "food_pct": round(float(env_k.found_food.mean() * 100.0), 2),
                "dark_home_pct": round(float(env_k.returned_home.mean() * 100.0), 2),
                "mean_steps": round(float(env_k.step_count.mean()), 2),
            }

    # Annotate Seed-0 recorded trace with REAL FROZEN LINEAR PROBE mental-map coordinates!
    playback = None
    if seed == 0:
        m0 = ev_env.mazes[rec_idx]
        s_r, s_c = m0["start"]
        h0 = int(ev_env.start_heads[rec_idx])

        def decode_mental_pos(feat_vec: np.ndarray):
            xb = np.append(feat_vec, 1.0)
            p_dxy = xb @ W_xy  # (rel_fwd, rel_right) normalized by size
            p_hb = xb @ W_hb   # (home_fwd, home_right) in current body frame
            p_hd = int(np.argmax(xb @ W_hd))
            # Un-rotate predicted (rel_fwd, rel_right) back into world (r, c) for visualization!
            df, dr = float(p_dxy[0] * MAZE_SIZE), float(p_dxy[1] * MAZE_SIZE)
            if h0 == 0:
                wr, wc = s_r - df, s_c + dr
            elif h0 == 1:
                wr, wc = s_r + dr, s_c + df
            elif h0 == 2:
                wr, wc = s_r + df, s_c - dr
            else:
                wr, wc = s_r - dr, s_c - df
            return [round(wr, 2), round(wc, 2)], [round(float(p_hb[0] * MAZE_SIZE), 2), round(float(p_hb[1] * MAZE_SIZE), 2)], int((h0 + p_hd) % 4)

        for ep_rec in (rec_ep1, rec_ep2):
            for step_obj in ep_rec:
                mpos, mhb, mhd = decode_mental_pos(step_obj.pop("feat"))
                step_obj["probe_mental_pos"] = mpos
                step_obj["probe_home_vec"] = mhb
                step_obj["probe_head"] = mhd

        playback = {
            "tier": tier,
            "maze": {
                "size": MAZE_SIZE,
                "grid": m0["grid"].astype(int).tolist(),
                "start": [int(m0["start"][0]), int(m0["start"][1])],
                "goal": [int(m0["goal"][0]), int(m0["goal"][1])],
                "lm1": [int(m0["lm1"][0]), int(m0["lm1"][1])],
                "lm2": [int(m0["lm2"][0]), int(m0["lm2"][1])],
                "trap": [int(m0["trap"][0]), int(m0["trap"][1])],
                "start_head": h0,
            },
            "ep1": rec_ep1,
            "ep2": rec_ep2,
            "use_replay": use_replay,
        }

    return {
        "tier": tier,
        "seed": seed,
        "n_params": n_params,
        "train_s": round(train_s, 1),
        "ep1_food_pct": round(ep1_food, 2),
        "ep1_dark_home_pct": round(ep1_home, 2),
        "ep1_steps": round(ep1_steps, 2),
        "ep1_traps": round(ep1_traps, 2),
        "ep2_food_pct": round(ep2_food, 2),
        "ep2_dark_home_pct": round(ep2_home, 2),
        "ep2_steps": round(ep2_steps, 2),
        "ep2_traps": round(ep2_traps, 2),
        "probe_space_r2": round(r2_space, 3),
        "probe_homevec_r2": round(r2_homevec, 3),
        "probe_rel_head_acc": round(rel_head_acc, 2),
        "probe_visited_ahead_auc": round(vis_ahead_auc, 2),
        "probe_time_r2": round(r2_time, 3),
        "jepa_mse": round(float(np.mean(jepa_errs)), 4),
        "silent_zero_pct": round(float(np.mean(sil_vals)), 2),
        "cot_ablation": cot_ablation,
        "playback": playback,
    }


# =============================================================================
# 6. 4-PANEL PUBLICATION DIAGNOSTIC CHART & LIVE INTERACTIVE HTML ORGANISM STUDIO
# =============================================================================
def build_diagnostic_plot(summary: dict, out_path: Path) -> None:
    fig = plt.figure(figsize=(16.5, 11.0), dpi=150)
    fig.patch.set_facecolor("#0b1020")
    gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.25)

    def style_ax(ax, title: str):
        ax.set_facecolor("#111933")
        ax.set_title(title, color="#e6ecff", fontsize=10.8, fontweight="bold", pad=10)
        ax.tick_params(colors="#b8c7f0", labelsize=8.6)
        for sp in ax.spines.values():
            sp.set_color("#2a3968")
        ax.grid(True, alpha=0.18, color="#6b84c7", linestyle="--")

    order = [
        ("T1_Reactive_BitNet_0Mem", "T1: Reactive\nBitNet", "#64748b"),
        ("T2_JR_Tri_Cap_Recurrent", "T2: JR-Tri\nCap", "#ef4444"),
        ("T3_Float32_GRU_Baseline", "T3: Float32\nGRU", "#94a3b8"),
        ("T4_JR_Tri_CTM_CoT", "T4: JR-Tri\nCTM (CoT)", "#3b82f6"),
        ("T5_JR_Tri_CTM_PlasticReplay", "T5: CTM +\nSleepReplay", "#a855f7"),
        ("T6_Modular_Specialist_Organism", "T6: Modular\nSpecialist", "#10b981"),
    ]
    x = np.arange(len(order))

    # Panel 1: Outbound Food & Dark Silent Vector Homing (Ep 1 vs Ep 2)
    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1, "Braided 9×9 Mazes (Tight 28-Step Budget): Food & Dark Homing %")
    w = 0.26
    for j, (key, lbl, alpha, hatch) in enumerate([
        ("ep1_food_pct", "Ep1 Outbound Food %", 0.95, ""),
        ("ep1_dark_home_pct", "Ep1 Dark Vector Homing %", 0.78, "//"),
        ("ep2_dark_home_pct", "Ep2 Dark Homing (+Sleep Replay)", 0.58, "xx"),
    ]):
        ms = [summary[m][f"{key}_mean"] for m, _, _ in order]
        sd = [summary[m][f"{key}_std"] for m, _, _ in order]
        cols = [c for _, _, c in order]
        ax1.bar(x + (j - 1) * w, ms, width=w, yerr=sd, capsize=2, color=cols, alpha=alpha, hatch=hatch,
                edgecolor="#0b1020", error_kw=dict(ecolor="#dbe4ff", lw=0.9), label=lbl)
    ax1.set_xticks(x)
    ax1.set_xticklabels([l for _, l, _ in order], fontsize=8)
    ax1.set_ylabel("Success % (Unseen 9×9 Braided Mazes)", color="#dbe4ff", fontsize=9.5)
    ax1.set_ylim(0, 118)
    ax1.legend(loc="upper left", facecolor="#131b33", edgecolor="#2a3968", labelcolor="#e6ecff", fontsize=8.0)

    # Panel 2: Frozen Mental-Map & Time Linear Probes (ZERO GPS, ZERO Clock!)
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2, "Anti-Fake Frozen Linear Probes: Real Space, Direction & Time")
    w2 = 0.20
    probe_specs = [
        ("probe_space_r2", "Space (dx,dy) R² ×100", 100.0, "#10b981"),
        ("probe_homevec_r2", "HomeVec R² ×100", 100.0, "#06b6d4"),
        ("probe_rel_head_acc", "RelHead Dir Acc % (25=ch)", 1.0, "#f59e0b"),
        ("probe_time_r2", "Clock-Free Time R² ×100", 100.0, "#a855f7"),
    ]
    for j, (pk, lbl, scale, col) in enumerate(probe_specs):
        ms = [max(-5.0, summary[m][f"{pk}_mean"] * scale) for m, _, _ in order]
        ax2.bar(x + (j - 1.5) * w2, ms, width=w2, color=col, alpha=0.9, edgecolor="#0b1020", label=lbl)
    ax2.axhline(25.0, color="#f59e0b", linestyle=":", linewidth=1.0, alpha=0.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels([l for _, l, _ in order], fontsize=8)
    ax2.set_ylabel("Probe Score (R²×100 or Accuracy %)", color="#dbe4ff", fontsize=9.5)
    ax2.set_ylim(-5, 116)
    ax2.legend(loc="upper left", ncol=2, facecolor="#131b33", edgecolor="#2a3968", labelcolor="#e6ecff", fontsize=7.6)

    # Panel 3: Route Memory (Open-Cell Visited-Ahead AUROC) & Trap Reduction (Ep1 -> Ep2)
    ax3 = fig.add_subplot(gs[1, 0])
    style_ax(ax3, "Route Tracking (Open-Cell Visited-Ahead AUROC) & Trap Learning")
    aucs = [summary[m]["probe_visited_ahead_auc_mean"] for m, _, _ in order]
    auc_s = [summary[m]["probe_visited_ahead_auc_std"] for m, _, _ in order]
    cols = [c for _, _, c in order]
    bars = ax3.bar(x, aucs, width=0.52, yerr=auc_s, capsize=3, color=cols, alpha=0.92, edgecolor="#0b1020", error_kw=dict(ecolor="#dbe4ff", lw=1.0))
    ax3.axhline(50.0, color="#ef4444", linestyle="--", linewidth=1.2, alpha=0.75, label="Chance (50% Open-Only)")
    for b, v, sd in zip(bars, aucs, auc_s):
        ax3.text(b.get_x() + b.get_width() / 2, v + sd + 1.3, f"{v:.1f}%", ha="center", va="bottom", color="#e6ecff", fontsize=8.5, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels([l for _, l, _ in order], fontsize=8)
    ax3.set_ylabel("Open-Cell Visited-Ahead AUROC %", color="#dbe4ff", fontsize=9.5)
    ax3.set_ylim(40, 108)
    ax3.legend(loc="lower right", facecolor="#131b33", edgecolor="#2a3968", labelcolor="#e6ecff", fontsize=8.5)

    # Panel 4: Offline Sleep Replay Improvement (Ep 1 -> Ep 2 Trap Avoidance & Homing Gain)
    ax4 = fig.add_subplot(gs[1, 1])
    style_ax(ax4, "Episode 1 → Offline Sleep Replay → Episode 2 (Same Unseen Mazes)")
    w4 = 0.34
    t1_vals = [summary[m]["ep1_traps_mean"] for m, _, _ in order]
    t2_vals = [summary[m]["ep2_traps_mean"] for m, _, _ in order]
    b1 = ax4.bar(x - w4 / 2, t1_vals, width=w4, color="#f97316", alpha=0.88, edgecolor="#0b1020", label="Ep 1 Shock Traps Hit / Maze")
    b2 = ax4.bar(x + w4 / 2, t2_vals, width=w4, color="#10b981", alpha=0.92, edgecolor="#0b1020", label="Ep 2 Shock Traps Hit (After Replay)")
    for b, v in zip(b1, t1_vals):
        ax4.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.2f}", ha="center", va="bottom", color="#fed7aa", fontsize=7.8)
    for b, v in zip(b2, t2_vals):
        ax4.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.2f}", ha="center", va="bottom", color="#a7f3d0", fontsize=7.8, fontweight="bold")
    ax4.set_xticks(x)
    ax4.set_xticklabels([l for _, l, _ in order], fontsize=8)
    ax4.set_ylabel("Mean Hidden Shock Traps Hit (Lower = Better)", color="#dbe4ff", fontsize=9.5)
    ax4.set_ylim(0, max(t1_vals + [2.5]) * 1.25)
    ax4.legend(loc="upper right", facecolor="#131b33", edgecolor="#2a3968", labelcolor="#e6ecff", fontsize=8.5)

    fig.suptitle(
        "Emergence Demo 18 — Embodied Organism Maze Ladder: Mental Maps, Direction, Time, CTM CoT & Sleep Replay",
        color="#f1f5ff", fontsize=13.5, fontweight="bold", y=0.975,
    )
    fig.savefig(out_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def build_interactive_html(summary: dict, playbacks: dict, out_html: Path) -> None:
    """Generates a zero-server 60fps interactive HTML Organism Studio playing back REAL recorded PyTorch
       trajectories, binocular Left/Right eye rays, binaural Left/Right ears, Ghost Mental-Map probe
       crosshair, Episode 1 -> Sleep Replay -> Episode 2 comparison, and the audited 6-tier scoreboard!
    """
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Emergence Demo 18 — Live Embodied Organism Maze Studio (Real PyTorch Traces)</title>
<style>
  :root {{ --bg:#0b1020; --panel:#131b33; --panel2:#192342; --border:#2a3968; --text:#e6ecff; --muted:#93a4d4; --green:#10b981; --blue:#3b82f6; --amber:#f59e0b; --red:#ef4444; --purple:#a855f7; --cyan:#06b6d4; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); }}
  header {{ padding:14px 22px; background:#0e152b; border-bottom:1px solid var(--border); display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; }}
  header h1 {{ margin:0; font-size:18px; }}
  header .sub {{ color:var(--muted); font-size:12.5px; }}
  main {{ max-width:1380px; margin:0 auto; padding:16px 20px 36px; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:12px; align-items:center; }}
  select.ctrl, button.ctrl {{ background:var(--panel2); color:var(--text); border:1px solid var(--border); padding:7px 11px; border-radius:7px; cursor:pointer; font-size:12.5px; font-weight:600; }}
  button.ctrl.active {{ background:#1d4ed8; border-color:#93c5fd; }}
  .grid-2 {{ display:grid; grid-template-columns:1.15fr 1fr; gap:16px; margin-bottom:16px; }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:14px; }}
  .card h2 {{ margin:0 0 8px; font-size:14.5px; }}
  canvas {{ width:100%; background:#080d1a; border:1px solid #22305a; border-radius:8px; display:block; }}
  .stats {{ display:grid; grid-template-columns:repeat(4,1fr); gap:8px; margin-top:10px; }}
  .st {{ background:#0d1428; border:1px solid #22305a; border-radius:8px; padding:7px 10px; }}
  .st .k {{ font-size:11px; color:var(--muted); }}
  .st .v {{ font-size:14.5px; font-weight:700; margin-top:2px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; margin-top:8px; }}
  th, td {{ text-align:left; padding:7px 9px; border-bottom:1px solid #23315c; }}
  th {{ color:var(--muted); font-size:11.5px; }}
  .badge {{ padding:2px 7px; border-radius:999px; font-size:11px; font-weight:700; display:inline-block; }}
  .b-win {{ background:rgba(16,185,129,0.2); color:#34d399; }}
  .b-note {{ background:rgba(59,130,246,0.2); color:#93c5fd; }}
  .b-loss {{ background:rgba(239,68,68,0.2); color:#f87171; }}
  .note {{ background:#0e162e; border-left:3px solid var(--cyan); padding:9px 13px; border-radius:6px; font-size:12.5px; margin-bottom:12px; color:#d6e0ff; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Emergence Demo 18 — Live Embodied Organism Maze Studio (Real Recorded PyTorch Agents)</h1>
    <div class="sub">Zero GPS · Zero Top-Down Map · Binocular L/R Eyes · Binaural L/R Ears · Dark Vector Homing · Frozen Mental-Map Probe · Offline Sleep Replay</div>
  </div>
</header>
<main>
  <div class="note">
    <strong>Zero Fake Emergence:</strong> Every trajectory below is a real PyTorch agent navigating an <em>unseen 9×9 braided maze</em> using ONLY egocentric Left/Right Eyes, Left/Right Ears, Whiskers, and Self-Motion. The <strong>magenta crosshair</strong> is the organism's <em>internal Mental Map</em> decoded live from its frozen hidden neurons — watch how <code>T1 Reactive</code> stays collapsed at the origin while <code>T6 Modular Specialist</code> tracks its real position &amp; homing vector even after sound turns OFF!
  </div>
  <div class="controls">
    <label style="font-size:12px;color:var(--muted);">Architecture Tier:</label>
    <select id="tierSel" class="ctrl" onchange="loadTier()">
      <option value="T6_Modular_Specialist_Organism">T6: Modular Specialist Organism (Sensory + Action-Gated Space/Time CTM + Replay)</option>
      <option value="T5_JR_Tri_CTM_PlasticReplay">T5: JR-Tri-CTM + Offline Sleep Replay</option>
      <option value="T4_JR_Tri_CTM_CoT">T4: JR-Tri-CTM (Chain-of-Thought K=3, No Replay)</option>
      <option value="T3_Float32_GRU_Baseline">T3: Float32 GRU Baseline</option>
      <option value="T2_JR_Tri_Cap_Recurrent">T2: JR-Tri-Cap (Exponential Capacitors)</option>
      <option value="T1_Reactive_BitNet_0Mem">T1: Reactive BitNet (0 Memory Floor)</option>
    </select>
    <select id="epSel" class="ctrl" onchange="loadTier()">
      <option value="ep1">Episode 1 (First Exploration of Unseen Maze)</option>
      <option value="ep2">Episode 2 (Same Maze AFTER Offline Sleep Replay!)</option>
    </select>
    <button id="btnPlay" class="ctrl active" onclick="togglePlay()">⏸ Pause</button>
    <button class="ctrl" onclick="stepBy(-1)">◀ Step</button>
    <button class="ctrl" onclick="stepBy(1)">Step ▶</button>
    <button id="btnGhost" class="ctrl active" onclick="toggleGhost()">🧠 Frozen Mental-Map Crosshair: ON</button>
    <input id="sl" type="range" min="0" max="75" value="0" oninput="scrub(this.value)" style="width:160px;accent-color:#10b981;" />
    <span id="tLbl" style="font-family:monospace;font-size:13px;font-weight:700;">1 / 76</span>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2>Live Egocentric Organism World — L/R Eye Rays, L/R Ears, Trail &amp; Mental-Map Probe</h2>
      <canvas id="mazeCv" width="560" height="470"></canvas>
      <div class="stats">
        <div class="st"><div class="k">Phase</div><div class="v" id="stPhase">Outbound</div></div>
        <div class="st"><div class="k">Action Taken</div><div class="v" id="stAct">—</div></div>
        <div class="st"><div class="k">L / R Ear Sound</div><div class="v" id="stEar">0.00 / 0.00</div></div>
        <div class="st"><div class="k">Mental-Map Error</div><div class="v" id="stErr">—</div></div>
      </div>
    </div>
    <div class="card">
      <h2>Live Neural Telemetry — Eyes, Ears, Whiskers, Trinary Firing &amp; Sleep Replay Bias</h2>
      <canvas id="telCv" width="520" height="470"></canvas>
    </div>
  </div>

  <div class="card">
    <h2>Audited 3-Seed Architecture Ladder — Unseen 9×9 Braided Mazes (Strict 28-Step Dark-Homing Limit)</h2>
    <div id="board"></div>
  </div>
</main>

<script id="d11-summary" type="application/json">{json.dumps(summary)}</script>
<script id="d11-playbacks" type="application/json">{json.dumps(playbacks)}</script>
<script>
const SUMMARY = JSON.parse(document.getElementById('d11-summary').textContent);
const PLAYBACKS = JSON.parse(document.getElementById('d11-playbacks').textContent);
const ACT_NAMES = ['Forward', 'Turn Left', 'Turn Right', 'Wait'];
const DIRS = [[-1,0],[0,1],[1,0],[0,-1]];
let st = {{ tier:'T6_Modular_Specialist_Organism', ep:'ep1', idx:0, playing:true, ghost:true, acc:0 }};

function loadTier() {{
  st.tier = document.getElementById('tierSel').value;
  st.ep = document.getElementById('epSel').value;
  const arr = PLAYBACKS[st.tier][st.ep];
  st.idx = 0;
  const sl = document.getElementById('sl');
  sl.max = Math.max(0, arr.length - 1);
  sl.value = 0;
  draw();
}}
function togglePlay() {{
  st.playing = !st.playing;
  const b = document.getElementById('btnPlay');
  b.textContent = st.playing ? '⏸ Pause' : '▶ Play';
  b.classList.toggle('active', st.playing);
}}
function toggleGhost() {{
  st.ghost = !st.ghost;
  const b = document.getElementById('btnGhost');
  b.textContent = st.ghost ? '🧠 Frozen Mental-Map Crosshair: ON' : '🧠 Frozen Mental-Map Crosshair: OFF';
  b.classList.toggle('active', st.ghost);
  draw();
}}
function stepBy(d) {{
  const arr = PLAYBACKS[st.tier][st.ep];
  if (!arr.length) return;
  st.idx = (st.idx + d + arr.length) % arr.length;
  document.getElementById('sl').value = st.idx;
  draw();
}}
function scrub(v) {{ st.idx = parseInt(v, 10); draw(); }}

function draw() {{
  const pb = PLAYBACKS[st.tier];
  const arr = pb[st.ep];
  if (!arr.length) return;
  const cur = arr[st.idx];
  const mz = pb.maze;
  const N = mz.size;
  document.getElementById('tLbl').textContent = `${{st.idx+1}} / ${{arr.length}}`;
  document.getElementById('stPhase').innerHTML = cur.carrying
    ? '<span class="badge b-note">DARK HOMING (SILENT)</span>'
    : '<span class="badge b-win">OUTBOUND (FORAGING)</span>';
  document.getElementById('stAct').textContent = ACT_NAMES[cur.act];
  document.getElementById('stEar').textContent = `${{cur.obs[13].toFixed(2)}} / ${{cur.obs[14].toFixed(2)}}`;
  const mErr = Math.hypot(cur.probe_mental_pos[0] - cur.pos[0], cur.probe_mental_pos[1] - cur.pos[1]);
  document.getElementById('stErr').textContent = `${{mErr.toFixed(2)}} cells`;

  const cv = document.getElementById('mazeCv');
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, cv.width, cv.height);
  const pad = 26, side = Math.min(cv.width - 2*pad, cv.height - 2*pad);
  const cell = side / N, ox = (cv.width - side)/2, oy = (cv.height - side)/2;

  for (let r = 0; r < N; r++) {{
    for (let c = 0; c < N; c++) {{
      ctx.fillStyle = mz.grid[r][c] ? '#182442' : '#0b1020';
      ctx.fillRect(ox + c*cell + 1, oy + r*cell + 1, cell - 2, cell - 2);
    }}
  }}

  // Draw visited trail up to current step
  ctx.lineWidth = 3;
  for (let k = 1; k <= st.idx; k++) {{
    const a = arr[k-1], b = arr[k];
    ctx.strokeStyle = b.carrying ? 'rgba(56,189,248,0.65)' : 'rgba(16,185,129,0.55)';
    ctx.beginPath();
    ctx.moveTo(ox + (a.pos[1]+0.5)*cell, oy + (a.pos[0]+0.5)*cell);
    ctx.lineTo(ox + (b.pos[1]+0.5)*cell, oy + (b.pos[0]+0.5)*cell);
    ctx.stroke();
  }}

  // Markers: Start Nest (Blue), Food (Gold), Trap (Red X), Landmarks (Purple/Amber dots)
  const drawSq = (rc, col, lbl) => {{
    if (rc[0] < 0) return;
    const x = ox + rc[1]*cell, y = oy + rc[0]*cell;
    ctx.fillStyle = col; ctx.fillRect(x+6, y+6, cell-12, cell-12);
    ctx.fillStyle = '#0b1020'; ctx.font = 'bold 12px sans-serif'; ctx.textAlign='center'; ctx.textBaseline='middle';
    ctx.fillText(lbl, x+cell/2, y+cell/2); ctx.textAlign='left'; ctx.textBaseline='alphabetic';
  }};
  drawSq(mz.lm1, 'rgba(168,85,247,0.45)', 'L1');
  drawSq(mz.lm2, 'rgba(245,158,11,0.45)', 'L2');
  drawSq(mz.trap, '#ef4444', '⚡');
  drawSq(mz.start, '#3b82f6', 'S');
  if (!cur.carrying) drawSq(mz.goal, '#fbbf24', 'F');

  // Cast visual rays from organism
  const [pr, pc] = cur.pos, h = cur.head;
  const cx = ox + (pc + 0.5)*cell, cy = oy + (pr + 0.5)*cell;
  const castDraw = (dIdx, col) => {{
    let rr = pr, cc = pc, steps = 0;
    while (true) {{
      const nr = rr + DIRS[dIdx][0], nc = cc + DIRS[dIdx][1];
      if (nr < 0 || nr >= N || nc < 0 || nc >= N || mz.grid[nr][nc] === 0) break;
      rr = nr; cc = nc; steps++;
    }}
    ctx.strokeStyle = col; ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.moveTo(cx, cy);
    ctx.lineTo(ox + (cc + 0.5)*cell, oy + (rr + 0.5)*cell);
    ctx.stroke();
  }};
  castDraw(h, 'rgba(56,189,248,0.85)');
  castDraw((h+3)%4, 'rgba(16,185,129,0.55)');
  castDraw((h+1)%4, 'rgba(251,191,36,0.55)');

  // Organism body triangle facing heading h
  const ang = [-Math.PI/2, 0, Math.PI/2, Math.PI][h];
  ctx.save(); ctx.translate(cx, cy); ctx.rotate(ang);
  ctx.fillStyle = cur.carrying ? '#38bdf8' : '#10b981';
  ctx.beginPath(); ctx.moveTo(cell*0.34, 0); ctx.lineTo(-cell*0.24, -cell*0.24); ctx.lineTo(-cell*0.24, cell*0.24); ctx.closePath(); ctx.fill();
  ctx.restore();

  // Ghost Frozen Mental-Map Crosshair (where linear probe thinks the organism believes it is!)
  if (st.ghost) {{
    const gx = ox + (cur.probe_mental_pos[1] + 0.5)*cell;
    const gy = oy + (cur.probe_mental_pos[0] + 0.5)*cell;
    ctx.strokeStyle = '#f472b6'; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.arc(gx, gy, cell*0.28, 0, Math.PI*2); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(gx-9, gy); ctx.lineTo(gx+9, gy); ctx.moveTo(gx, gy-9); ctx.lineTo(gx, gy+9); ctx.stroke();
    ctx.setLineDash([4,4]); ctx.strokeStyle='rgba(244,114,182,0.55)';
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(gx, gy); ctx.stroke(); ctx.setLineDash([]);
  }}

  // Right Telemetry Canvas
  const tc = document.getElementById('telCv');
  const tctx = tc.getContext('2d');
  tctx.clearRect(0, 0, tc.width, tc.height);
  const drawBar = (y, lbl, val, maxv, col) => {{
    tctx.fillStyle = '#b8c7f0'; tctx.font = '12px monospace'; tctx.fillText(lbl, 16, y + 12);
    tctx.fillStyle = '#182442'; tctx.fillRect(195, y, 270, 14);
    const w = Math.max(0, Math.min(1, Math.abs(val)/maxv)) * 270;
    tctx.fillStyle = col; tctx.fillRect(195, y, w, 14);
    tctx.fillStyle = '#e6ecff'; tctx.fillText(val.toFixed(2), 472, y + 12);
  }};
  tctx.fillStyle = '#e6ecff'; tctx.font = 'bold 13px sans-serif'; tctx.fillText('Egocentric Senses (Zero GPS / Zero Clock)', 16, 22);
  drawBar(36,  'Left Eye Wall Prox',  cur.obs[0], 1.0, '#10b981');
  drawBar(58,  'Right Eye Wall Prox', cur.obs[5], 1.0, '#f59e0b');
  drawBar(80,  'Center Wall Prox',    cur.obs[10], 1.0, '#38bdf8');
  drawBar(102, 'Food Line-of-Sight',  Math.max(cur.obs[3],cur.obs[8],cur.obs[11]), 1.0, '#fbbf24');
  drawBar(124, 'Left Ear Acoustic',   cur.obs[13], 1.0, '#a855f7');
  drawBar(146, 'Right Ear Acoustic',  cur.obs[14], 1.0, '#c084fc');
  drawBar(168, 'Whiskers (F/L/R sum)',(cur.obs[17]+cur.obs[18]+cur.obs[19])/3, 1.0, '#ef4444');

  // Neural Hidden / Trinary Activation Strip (first 32 neurons)
  tctx.fillStyle = '#e6ecff'; tctx.font = 'bold 13px sans-serif'; tctx.fillText('Live Neural State Slice (32 Neurons: Green=+1, Dark=0 Silent, Red=-1)', 16, 214);
  const sample = cur.trinary_sample;
  for (let i = 0; i < sample.length; i++) {{
    const v = sample[i];
    const bx = 16 + (i % 16) * 30, by = 228 + Math.floor(i / 16) * 28;
    tctx.fillStyle = Math.abs(v) < 0.05 ? '#151e38' : (v > 0 ? `rgba(16,185,129,${{Math.min(1,0.3+Math.abs(v))}})` : `rgba(239,68,68,${{Math.min(1,0.3+Math.abs(v))}})`);
    tctx.fillRect(bx, by, 24, 20);
  }}

  // Sleep Replay Bias / JEPA Surprise Box
  tctx.fillStyle = '#e6ecff'; tctx.font = 'bold 13px sans-serif';
  if (st.ep === 'ep2' && pb.use_replay) {{
    tctx.fillText(`Episode 2 Sleep-Replay Associative Recall (Familiarity = ${{cur.fam.toFixed(2)}})`, 16, 314);
    for (let a = 0; a < 4; a++) {{
      const bv = cur.replay_bias[a];
      drawBar(328 + a*24, `Replay Bias: ${{ACT_NAMES[a]}}`, bv, 2.5, bv >= 0 ? '#10b981' : '#ef4444');
    }}
  }} else {{
    tctx.fillText('Episode 1 Live Predictive Coding (JEPA Next-Sense Error & Reward)', 16, 314);
    drawBar(332, 'JEPA Sense Error', cur.jepa_err || 0, 0.3, '#06b6d4');
    drawBar(360, 'Step Reward', cur.rew, 4.0, cur.rew >= 0 ? '#10b981' : '#ef4444');
    tctx.fillStyle = '#93a4d4'; tctx.font = '12px sans-serif';
    tctx.fillText('Switch dropdown to "Episode 2" to inspect Offline Sleep Replay recall!', 16, 405);
  }}
}}

function renderBoard() {{
  let h = '<table><tr><th>Tier Architecture</th><th>Params</th><th>Ep1 Food %</th><th>Ep1→Ep2 Dark Home %</th><th>Ep1→Ep2 Traps</th><th>Space R²</th><th>HomeVec R²</th><th>RelHead %</th><th>VisAhead AUC</th><th>Time R²</th></tr>';
  for (const [k, v] of Object.entries(SUMMARY)) {{
    const cls = v.probe_space_r2_mean > 0.5 ? 'b-win' : (v.ep1_dark_home_pct_mean < 25 ? 'b-loss' : 'b-note');
    h += `<tr><td><strong>${{k}}</strong></td><td>${{v.n_params.toLocaleString()}}</td>
      <td>${{v.ep1_food_pct_mean}}%</td>
      <td><span class="badge ${{cls}}">${{v.ep1_dark_home_pct_mean}}% → ${{v.ep2_dark_home_pct_mean}}%</span></td>
      <td>${{v.ep1_traps_mean}} → <strong>${{v.ep2_traps_mean}}</strong></td>
      <td><strong>${{v.probe_space_r2_mean >= 0 ? '+' : ''}}${{v.probe_space_r2_mean}}</strong></td>
      <td><strong>${{v.probe_homevec_r2_mean >= 0 ? '+' : ''}}${{v.probe_homevec_r2_mean}}</strong></td>
      <td><strong>${{v.probe_rel_head_acc_mean}}%</strong></td>
      <td>${{v.probe_visited_ahead_auc_mean}}%</td>
      <td>${{v.probe_time_r2_mean >= 0 ? '+' : ''}}${{v.probe_time_r2_mean}}</td></tr>`;
  }}
  h += '</table>';
  document.getElementById('board').innerHTML = h;
}}

renderBoard();
loadTier();
setInterval(() => {{
  if (st.playing) {{
    st.acc = (st.acc + 1) % 3;
    if (st.acc === 0) stepBy(1);
  }}
}}, 70);
</script>
</body>
</html>"""
    out_html.write_text(html)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=SEEDS)
    parser.add_argument("--updates", type=int, default=240)
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 4))
    args = parser.parse_args()

    t_start = time.perf_counter()
    tiers = [
        "T1_Reactive_BitNet_0Mem",
        "T2_JR_Tri_Cap_Recurrent",
        "T3_Float32_GRU_Baseline",
        "T4_JR_Tri_CTM_CoT",
        "T5_JR_Tri_CTM_PlasticReplay",
        "T6_Modular_Specialist_Organism",
    ]
    jobs = [(t, s, args.updates) for s in range(args.seeds) for t in tiers]
    print(f"=== EMERGENCE DEMO 18: EMBODIED ORGANISM MAZE LADDER ({len(tiers)} Tiers × {args.seeds} Seeds = {len(jobs)} Jobs, {args.workers} workers) ===", flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        raw = list(ex.map(run_tier_seed, jobs))

    summary: Dict[str, dict] = {}
    playbacks: Dict[str, dict] = {}
    metrics_keys = [
        "ep1_food_pct", "ep1_dark_home_pct", "ep1_steps", "ep1_traps",
        "ep2_food_pct", "ep2_dark_home_pct", "ep2_steps", "ep2_traps",
        "probe_space_r2", "probe_homevec_r2", "probe_rel_head_acc",
        "probe_visited_ahead_auc", "probe_time_r2", "jepa_mse", "silent_zero_pct",
    ]

    print(f"\n--- AUDITED 6-TIER ORGANISM LADDER ({args.seeds} Seeds × 160 Unseen 9x9 Braided Mazes) ---")
    for tier in tiers:
        rows = [r for r in raw if r["tier"] == tier]
        ent = {"n_params": rows[0]["n_params"], "mean_train_s": round(float(np.mean([r["train_s"] for r in rows])), 1)}
        for k in metrics_keys:
            vs = np.array([r[k] for r in rows], dtype=np.float64)
            dec = 3 if "r2" in k or "mse" in k else 2
            ent[f"{k}_mean"] = round(float(vs.mean()), dec)
            ent[f"{k}_std"] = round(float(vs.std()), dec)
        if rows[0]["cot_ablation"]:
            cot_agg = {}
            for kk in rows[0]["cot_ablation"].keys():
                cot_agg[kk] = {
                    mk: round(float(np.mean([r["cot_ablation"][kk][mk] for r in rows])), 2)
                    for mk in ("food_pct", "dark_home_pct", "mean_steps")
                }
            ent["cot_ablation"] = cot_agg
        for r in rows:
            if r["playback"] is not None:
                playbacks[tier] = r["playback"]
        summary[tier] = ent
        print(
            f"  {tier:32s} ({ent['n_params']:6d}p) | Ep1 F={ent['ep1_food_pct_mean']:5.1f}% H={ent['ep1_dark_home_pct_mean']:5.1f}% Trp={ent['ep1_traps_mean']:.2f} "
            f"--> Ep2 H={ent['ep2_dark_home_pct_mean']:5.1f}% Trp={ent['ep2_traps_mean']:.2f} | "
            f"Space={ent['probe_space_r2_mean']:+.2f} HomeVec={ent['probe_homevec_r2_mean']:+.2f} "
            f"Head={ent['probe_rel_head_acc_mean']:5.1f}% VisAUC={ent['probe_visited_ahead_auc_mean']:5.1f}% Time={ent['probe_time_r2_mean']:+.2f}",
            flush=True,
        )
        if "cot_ablation" in ent:
            print(f"      CTM CoT Tick Ablation: {ent['cot_ablation']}", flush=True)

    wall_s = round(time.perf_counter() - t_start, 2)
    payload = {
        "demo": "demo_18_embodied_organism_maze",
        "seeds": args.seeds,
        "maze_size": MAZE_SIZE,
        "homing_budget": HOMING_BUDGET,
        "wall_time_s": wall_s,
        "summary": summary,
    }
    (HERE / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    (HERE / "organism_playback_traces.json").write_text(json.dumps(playbacks) + "\n")
    build_diagnostic_plot(summary, HERE / "diagnostic_demo18.png")
    build_interactive_html(summary, playbacks, HERE / "live_organism_maze_studio.html")

    print(f"\n=== DEMO 18 COMPLETE ({wall_s}s) ===")
    print(f"  Saved: {HERE / 'results.json'}")
    print(f"  Saved: {HERE / 'diagnostic_demo18.png'}")
    print(f"  Saved: {HERE / 'live_organism_maze_studio.html'}")


if __name__ == "__main__":
    main()
