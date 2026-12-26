//! The needs world: labs/games-worm/ep05_snake_needs/needs.py's `Games` for one game.
//!
//! The memory world's rules with TWO reserves (energy and water; the snake dies when either is empty) and a fifth
//! thing, a pond at a fixed cell that fills the water. Five colours and tones, 23 senses, a 5-slot memory.
//! Every sum is done in the order needs.py does it.

use crate::game::{body_cells, mod4, BITE, BONUS_TO, BUMP, CELLS, DC, DECAY, DR, EVERY, EV_BITTEN, EV_BONUS, EV_BUMPED, EV_DIED, EV_FOOD, EV_POISON, FADE, FLOOR, FOOD_TO,
                  FULL, HUNT_EVERY, LASTS, NEVER, POISON, REST, S, STRONG, STUCK};
use crate::rng::Rng;

/// eye 4, two ears x 5 tones, 2 whiskers, 4 inside (energy, water, gave, took), 3 recall
pub const NEEDS_SENSES: usize = 23;
/// both reserves start here, and a drink fills the water to it
pub const FULL_TANK: f64 = 100.0;
/// the snake stepped onto the pond on this move
pub const EV_DRANK: u32 = 64;

/// Everything about a needs-world game that is dealt before it starts.
#[derive(Clone, Debug, PartialEq)]
pub struct NeedsDeal {
    /// the cells food and poison will appear on, in order
    pub seq: Vec<u16>,
    /// the cell of each bonus
    pub bseq: Vec<u16>,
    /// the heading at the start: 0 up, 1 right, 2 down, 3 left
    pub dir: u8,
    /// colour[thing] for food / bonus / poison / predator / pond: 0 red, 1 blue, 2 purple, 3 yellow, 4 cyan. The tone is the same number.
    pub colour: [u8; 5],
    /// the predator's first cell
    pub hunter: u16,
    /// the pond's cell, for the whole game
    pub pond: u16,
}

impl NeedsDeal {
    /// a deal from the engine's own generator (not torch's: see rng.rs)
    pub fn random(seed: u32) -> NeedsDeal {
        let mut g = Rng::new(0x9EED_0000_0000_0000 ^ seed as u64);
        let seq = (0..700).map(|_| g.below(CELLS as u32) as u16).collect();
        let bseq = (0..200).map(|_| g.below(CELLS as u32) as u16).collect();
        let dir = g.below(4) as u8;
        let mut colour = [0u8, 1, 2, 3, 4];
        for i in (1..5).rev() {
            colour.swap(i, g.below(i as u32 + 1) as usize);
        }
        let hunter = g.below(CELLS as u32) as u16;
        NeedsDeal { seq, bseq, dir, colour, hunter, pond: g.below(CELLS as u32) as u16 }
    }
}

/// One life in the needs world.
pub struct Needs {
    /// the snake's own move count when it entered each cell
    stamp: Vec<i32>,
    pub deal: NeedsDeal,
    pub r: i32,
    pub c: i32,
    pub dir: i32,
    pub t: i32,
    pub own: i32,
    pub length: i32,
    ptr: usize,
    pub stuck: i32,
    pub rest: i32,
    pub energy: f64,
    pub water: f64,
    /// what the last move gave or took, energy and water together; sensed on the next move
    pub felt: f64,
    /// min(energy, water) after each move the snake was alive at the end of, added up
    pub need_sum: f64,
    /// (energy + water) / 2 after each such move, added up (not selected by needs.py: `Settings::needs_ease`)
    pub both_sum: f64,
    pub alive: bool,
    pub taken: bool,
    /// moves the snake was still alive after
    pub life: i32,
    pub food: i32,
    pub poison: i32,
    pub hunter: i32,
    /// food, bonus, poison eaten, and drinks
    pub count: [i32; 4],
    pub bites: i32,
    pub bumps: i32,
    /// is the memory written to (false: the three recall senses stay 0)
    pub mem_on: bool,
    /// memory[tone]: what the snake remembers of each tone, -1 .. +1
    pub memory: [f64; 5],
    /// the tone that was loudest (both ears added) just before the last move
    pub loudest: usize,
}

impl Needs {
    /// `on`: the memory is written to; false = the control, whose three recall senses are always 0.
    pub fn new(deal: &NeedsDeal, on: bool) -> Needs {
        let mut g = Needs {
            stamp: vec![NEVER; CELLS], deal: deal.clone(), r: S / 2, c: S / 2, dir: deal.dir as i32, t: 0, own: 0, length: 3, ptr: 0, stuck: 0, rest: 0,
            energy: FULL_TANK, water: FULL_TANK, felt: 0.0, need_sum: 0.0, both_sum: 0.0, alive: true, taken: false, life: 0, food: 0, poison: 0, hunter: deal.hunter as i32,
            count: [0; 4], bites: 0, bumps: 0, mem_on: on, memory: [0.0; 5], loudest: 0,
        };
        g.stamp[(g.r * S + g.c) as usize] = 0;
        g.food = g.place(true, 0);
        g.poison = g.place(true, 0);
        g
    }

    /// the next cell of the list that the snake is not on (8 tries, as needs.py)
    fn place(&mut self, mut need: bool, mut old: i32) -> i32 {
        for _ in 0..8 {
            if !need {
                break;
            }
            let cand = self.deal.seq[self.ptr % self.deal.seq.len()] as i32;
            self.ptr += 1;
            old = cand;
            need = self.stamp[cand as usize] > self.own - self.length;
        }
        old
    }

    pub fn bonus_cell(&self) -> i32 {
        self.deal.bseq[(self.t / EVERY) as usize % self.deal.bseq.len()] as i32
    }
    pub fn bonus_there(&self) -> bool {
        LASTS - self.t % EVERY > 0 && !self.taken
    }
    /// cells of food / bonus / poison / predator / pond, and which are on the grid now
    pub fn items(&self) -> ([i32; 5], [bool; 5]) {
        ([self.food, self.bonus_cell(), self.poison, self.hunter, self.deal.pond as i32], [true, self.bonus_there(), true, true, true])
    }
    pub fn head(&self) -> i32 {
        self.r * S + self.c
    }

    /// Look along a line from the head: distance to the first thing, whether it is body, and which items are there.
    fn ray(&self, rel: i32, items: Option<&([i32; 5], [bool; 5])>) -> (i32, bool, [bool; 5]) {
        let d = mod4(self.dir + rel) as usize;
        let wall = [self.r + 1, S - self.c, S - self.r, self.c + 1][d]; // steps to the first cell off the grid
        let (mut end, mut at) = (wall, [0; 5]);
        if let Some((cells, there)) = items {
            for i in 0..5 {
                let (dr, dc) = (cells[i] / S - self.r, cells[i] % S - self.c);
                let k = dr * DR[d] + dc * DC[d];
                if there[i] && k >= 1 && dr == k * DR[d] && dc == k * DC[d] {
                    at[i] = k;
                    end = end.min(k);
                }
            }
        }
        let (step, limit) = (DR[d] * S + DC[d], self.own + 1 - self.length);
        let mut idx = self.head();
        for k in 1..end {
            idx += step;
            if self.stamp[idx as usize] > limit {
                return (k, true, [false; 5]);
            }
        }
        if end == wall {
            return (wall, false, [false; 5]);
        }
        (end, self.stamp[(idx + step) as usize] > limit, core::array::from_fn(|i| at[i] == end))
    }

    /// the two ears: how loud each tone is on the left [0..5] and on the right [5..10]
    fn ears(&self, x: &mut [f64]) {
        let (cells, there) = self.items();
        for v in x[..10].iter_mut() {
            *v = 0.0;
        }
        let d2 = mod4(self.dir + 1) as usize;
        for i in 0..5 {
            let (fr, fc) = ((cells[i] / S - self.r) as f64, (cells[i] % S - self.c) as f64);
            let far = (fr * fr + fc * fc).sqrt();
            let side = (fr * DR[d2] as f64 + fc * DC[d2] as f64) / far.max(1e-9); // -1 fully to the left ... +1 fully to the right
            let loud = (if there[i] { 1.0 } else { 0.0 }) / (1.0 + far / FADE);
            let tone = self.deal.colour[i] as usize;
            x[tone] += loud * (1.0 - 0.6 * side) / 1.6;
            x[5 + tone] += loud * (1.0 + 0.6 * side) / 1.6;
        }
    }

    /// the tone heard most strongly now, both ears added (of equal tones, the lowest): needs.py's `loudest`
    pub fn loudest_now(&self) -> usize {
        let mut ears = [0.0; 10];
        self.ears(&mut ears);
        let mut best = 0;
        for tone in 1..5 {
            if ears[tone] + ears[5 + tone] > ears[best] + ears[5 + best] {
                best = tone;
            }
        }
        best
    }

    /// the 23 senses: eye (red, green, blue, white) 0-3, left ear 4-8, right ear 9-13, whiskers 14-15, inside 16-19
    /// (energy, water, gave, took), recall 20-22. needs.py's eye and whiskers are 32-bit numbers, so they are rounded
    /// to 32 bits here too.
    pub fn senses(&self, x: &mut [f64]) {
        let items = self.items();
        let (dist, body, item) = self.ray(0, Some(&items));
        let seen = item.iter().any(|&b| b);
        // two things on one cell show the first one's colour
        let col = item.iter().position(|&b| b).map_or(0, |i| self.deal.colour[i] as usize);
        let dim = (1.0 + dist as f64 / FADE) as f32;
        let (red, green, blue) = (col == 0 || col == 2 || col == 3, col == 3 || col == 4, col == 1 || col == 2 || col == 4);
        let light = [seen && red, (body && !seen) || (seen && green), seen && blue, !seen && !body];
        for i in 0..4 {
            x[i] = ((if light[i] { 1.0 } else { 0.0 }) / dim as f64) as f32 as f64;
        }
        self.ears(&mut x[4..14]);
        x[14] = (1.0 / self.ray(-1, None).0 as f64) as f32 as f64;
        x[15] = (1.0 / self.ray(1, None).0 as f64) as f32 as f64;
        x[16] = self.energy / 100.0;
        x[17] = self.water / 100.0;
        x[18] = self.felt.max(0.0) / 50.0;
        x[19] = (-self.felt).max(0.0) / 50.0;
        let (mut left, mut right) = (0.0, 0.0); // added tone by tone, in order, as needs.py adds them
        for tone in 0..5 {
            left += x[4 + tone] * self.memory[tone];
            right += x[9 + tone] * self.memory[tone];
        }
        x[20] = left;
        x[21] = right;
        x[22] = if seen { self.memory[col] / dim as f64 } else { 0.0 };
    }

    /// turn: -1 left, 0 straight, +1 right. Returns what happened to the snake on this move (EV_ bits).
    pub fn step(&mut self, turn: i32) -> u32 {
        if !self.alive {
            return 0;
        }
        self.loudest = self.loudest_now(); // as the senses of this move heard it
        let mut ev = 0;
        let mover = self.stuck == 0;
        if mover {
            self.dir = mod4(self.dir + turn);
        }
        let (r, c) = (self.r + DR[self.dir as usize], self.c + DC[self.dir as usize]);
        let out = r < 0 || r >= S || c < 0 || c >= S;
        let idx = if out { -1 } else { r * S + c };
        let crash = out || self.stamp[idx as usize] > self.own + 1 - self.length;
        let go = mover && !crash;
        self.t += 1;
        if self.t % EVERY == 0 {
            self.taken = false;
        }
        if go {
            self.own += 1;
            self.r = r;
            self.c = c;
            self.stamp[idx as usize] = self.own;
        }
        let (cells, there) = self.items();
        let e = [go && there[0] && cells[0] == idx, go && there[1] && cells[1] == idx, go && there[2] && cells[2] == idx];
        let drink = go && idx == cells[4];
        for k in 0..3 {
            self.count[k] += e[k] as i32;
        }
        self.count[3] += drink as i32;
        let (old_e, old_w) = (self.energy, self.water);
        let mut h = old_e;
        let hurt = |h: f64, amount: f64| h.min((h - amount).max(FLOOR)); // never below the floor
        if e[0] {
            h = h.max(FOOD_TO);
            ev |= EV_FOOD;
        }
        if e[1] {
            h = h.max(BONUS_TO);
            ev |= EV_BONUS;
        }
        if e[2] {
            h = hurt(h, POISON);
            ev |= EV_POISON;
        }
        let bump = mover && crash;
        if bump {
            h = hurt(h, BUMP);
            ev |= EV_BUMPED;
        }
        let (mut hr, mut hc) = (self.hunter / S, self.hunter % S); // the predator: one cell toward the head, every 3rd move
        let (dr, dc) = (self.r - hr, self.c - hc);
        if self.rest == 0 && self.t % HUNT_EVERY == 0 {
            if dr.abs() >= dc.abs() {
                hr += dr.signum();
            } else {
                hc += dc.signum();
            }
        }
        self.hunter = hr * S + hc;
        let bite = self.rest == 0 && (self.r - hr).abs() + (self.c - hc).abs() <= 1;
        if bite {
            h = hurt(h, BITE);
            ev |= EV_BITTEN;
        }
        self.rest = if bite { REST } else { (self.rest - 1).max(0) };
        self.bites += bite as i32;
        self.bumps += bump as i32;
        let w = if drink { FULL_TANK } else { old_w };
        if drink {
            ev |= EV_DRANK;
        }
        self.felt = (h - old_e) + (w - old_w);
        if self.mem_on && self.felt.abs() >= STRONG {
            self.memory[self.loudest] = (self.felt / FULL).clamp(-1.0, 1.0); // one experience overwrites that tone's slot
        }
        self.energy = h - DECAY;
        self.water = w - DECAY;
        self.stuck = if e[2] { STUCK } else { (self.stuck - 1).max(0) };
        self.length += e[0] as i32 + 2 * e[1] as i32;
        if e[1] {
            self.taken = true;
        }
        self.food = self.place(e[0], self.food);
        self.poison = self.place(e[2], self.poison);
        self.alive = self.energy > 0.0 && self.water > 0.0; // only an empty reserve kills
        if self.alive {
            self.life += 1;
            self.need_sum += self.energy.min(self.water);
            self.both_sum += (self.energy + self.water) / 2.0;
        } else {
            ev |= EV_DIED;
        }
        ev
    }

    /// the snake's cells, head first
    pub fn body(&self) -> Vec<i32> {
        body_cells(&self.stamp, self.own - self.length)
    }
}
