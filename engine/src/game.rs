//! The worm games, one snake each.
//!
//! `Predator` is labs/games-worm/ep03_snake_predator/predator.py's `Games` for one game with no colour swap, written
//! from src/worm/life.ts (the tested TypeScript port). `Snake` is labs/games-worm/ep01_snake/snake.py's `Games`,
//! written from src/worm/worm.ts. Every sum is done in the order those ports do it.
//!
//! The memory world is `Predator` too (`Predator::memory_world`): labs/games-worm/ep04_snake_memory/memory.py's
//! `Games`. It is the predator world with 3 more senses and a 4-slot memory in the snake's body, one slot per tone.

use crate::rng::Rng;

pub const S: i32 = 64;
pub const CELLS: usize = (S * S) as usize;
pub(crate) const DR: [i32; 4] = [-1, 0, 1, 0]; // up, right, down, left
pub(crate) const DC: [i32; 4] = [0, 1, 0, -1];
pub(crate) const NEVER: i32 = -1_000_000_000;

// predator.py's rules
pub const EVERY: i32 = 150;
pub const LASTS: i32 = 70;
pub const FADE: f64 = 8.0;
pub const HEALTH: f64 = 100.0;
pub const DECAY: f64 = 0.25;
pub const FOOD_TO: f64 = 90.0;
pub const BONUS_TO: f64 = 110.0;
pub const POISON: f64 = 30.0;
pub const STUCK: i32 = 10;
pub const HUNT_EVERY: i32 = 3;
pub const BITE: f64 = 20.0;
pub const REST: i32 = 40;
pub const BUMP: f64 = 5.0;
pub const FLOOR: f64 = 5.0;
/// snake.py: moves without food before the first Snake starves
pub const HUNGER: i32 = 400;

/// memory.py: a health change this big is remembered ...
pub const STRONG: f64 = 10.0;
/// ... and one this big is remembered as -1 or +1
pub const FULL: f64 = 30.0;

pub const PREDATOR_SENSES: usize = 17;
/// the memory world: the predator world's 17, then 3 "recall" senses
pub const MEMORY_SENSES: usize = 20;
/// the most senses any game has
pub const MOST_SENSES: usize = crate::needs::NEEDS_SENSES;
pub const SNAKE_SENSES: usize = 7;

/// What one move did to the snake, as bits that can be added: a snake can eat and be bitten on the same move.
pub const EV_FOOD: u32 = 1;
pub const EV_BONUS: u32 = 2;
pub const EV_POISON: u32 = 4;
pub const EV_BITTEN: u32 = 8;
pub const EV_BUMPED: u32 = 16;
pub const EV_DIED: u32 = 32;

pub(crate) fn mod4(n: i32) -> i32 {
    n.rem_euclid(4)
}

/// Everything about a game that is dealt before it starts. The first Snake uses only `seq` (its food cells) and `dir`.
#[derive(Clone, Debug, PartialEq)]
pub struct Deal {
    /// the cells food and poison will appear on, in order
    pub seq: Vec<u16>,
    /// the cell of each bonus
    pub bseq: Vec<u16>,
    /// the heading at the start: 0 up, 1 right, 2 down, 3 left
    pub dir: u8,
    /// colour[thing] for food / bonus / poison / predator: 0 red, 1 blue, 2 purple, 3 yellow. The tone is the same number.
    pub colour: [u8; 4],
    /// the predator's first cell
    pub hunter: u16,
}

impl Deal {
    /// a deal from the engine's own generator (not torch's: see rng.rs)
    pub fn random(seed: u32) -> Deal {
        let mut g = Rng::new(0xDEA1_0000_0000_0000 ^ seed as u64);
        let seq = (0..700).map(|_| g.below(CELLS as u32) as u16).collect();
        let bseq = (0..200).map(|_| g.below(CELLS as u32) as u16).collect();
        let dir = g.below(4) as u8;
        let mut colour = [0u8, 1, 2, 3];
        for i in (1..4).rev() {
            colour.swap(i, g.below(i as u32 + 1) as usize);
        }
        Deal { seq, bseq, dir, colour, hunter: g.below(CELLS as u32) as u16 }
    }
}

/// One life in the predator world.
pub struct Predator {
    /// the snake's own move count when it entered each cell
    stamp: Vec<i32>,
    pub deal: Deal,
    pub r: i32,
    pub c: i32,
    pub dir: i32,
    pub t: i32,
    pub own: i32,
    pub length: i32,
    ptr: usize,
    pub stuck: i32,
    pub rest: i32,
    pub health: f64,
    /// what the last move gave or took; sensed on the next move
    pub felt: f64,
    /// health after each move the snake was alive at the end of, added up
    pub health_sum: f64,
    pub alive: bool,
    pub taken: bool,
    /// moves the snake was still alive after
    pub life: i32,
    pub food: i32,
    pub poison: i32,
    pub hunter: i32,
    /// food, bonus, poison eaten
    pub count: [i32; 3],
    /// [first 500 moves, 500-1,500, later] x [bites, bumps]
    pub hurt: [[i32; 2]; 3],
    /// moves alive in each of those
    pub lived: [i32; 3],
    /// true: the memory world (20 senses; the eye takes the colour of the FIRST thing on a cell that holds two)
    pub recall: bool,
    /// is the memory written to (false: the three recall senses stay 0)
    pub mem_on: bool,
    /// memory[tone]: what the snake remembers of each tone, -1 .. +1
    pub memory: [f64; 4],
    /// the tone that was loudest (both ears added) just before the last move
    pub loudest: usize,
}

impl Predator {
    pub fn new(deal: &Deal) -> Predator {
        let mut g = Predator {
            stamp: vec![NEVER; CELLS], deal: deal.clone(), r: S / 2, c: S / 2, dir: deal.dir as i32, t: 0, own: 0, length: 3, ptr: 0,
            stuck: 0, rest: 0, health: HEALTH, felt: 0.0, health_sum: 0.0, alive: true, taken: false, life: 0, food: 0, poison: 0,
            hunter: deal.hunter as i32, count: [0; 3], hurt: [[0; 2]; 3], lived: [0; 3], recall: false, mem_on: false, memory: [0.0; 4],
            loudest: 0,
        };
        g.stamp[(g.r * S + g.c) as usize] = 0;
        g.food = g.place(true, 0);
        g.poison = g.place(true, 0);
        g
    }

    /// A life in the memory world (memory.py). `on`: the memory is written to; false = the control, whose three
    /// recall senses are always 0.
    pub fn memory_world(deal: &Deal, on: bool) -> Predator {
        let mut g = Predator::new(deal);
        g.recall = true;
        g.mem_on = on;
        g
    }

    /// the next cell of the list that the snake is not on (8 tries, as predator.py)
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
    /// cells of food / bonus / poison / predator, and which are on the grid now
    pub fn items(&self) -> ([i32; 4], [bool; 4]) {
        ([self.food, self.bonus_cell(), self.poison, self.hunter], [true, self.bonus_there(), true, true])
    }
    pub fn head(&self) -> i32 {
        self.r * S + self.c
    }

    /// Look along a line from the head: distance to the first thing, whether it is body, and which items are there.
    /// (The items on the line are found from their cells; only the cells before the nearest of them, or before the
    /// wall, are looked at for body.)
    fn ray(&self, rel: i32, items: Option<&([i32; 4], [bool; 4])>) -> (i32, bool, [bool; 4]) {
        let d = mod4(self.dir + rel) as usize;
        let wall = [self.r + 1, S - self.c, S - self.r, self.c + 1][d]; // steps to the first cell off the grid
        let (mut end, mut at) = (wall, [0; 4]);
        if let Some((cells, there)) = items {
            for i in 0..4 {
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
                return (k, true, [false; 4]);
            }
        }
        if end == wall {
            return (wall, false, [false; 4]);
        }
        (end, self.stamp[(idx + step) as usize] > limit, [at[0] == end, at[1] == end, at[2] == end, at[3] == end])
    }

    /// the two ears: how loud each tone is on the left [0..4] and on the right [4..8]
    fn ears(&self, x: &mut [f64]) {
        let (cells, there) = self.items();
        for v in x[..8].iter_mut() {
            *v = 0.0;
        }
        let d2 = mod4(self.dir + 1) as usize;
        for i in 0..4 {
            let (fr, fc) = ((cells[i] / S - self.r) as f64, (cells[i] % S - self.c) as f64);
            let far = (fr * fr + fc * fc).sqrt();
            let side = (fr * DR[d2] as f64 + fc * DC[d2] as f64) / far.max(1e-9); // -1 fully to the left ... +1 fully to the right
            let loud = (if there[i] { 1.0 } else { 0.0 }) / (1.0 + far / FADE);
            let tone = self.deal.colour[i] as usize;
            x[tone] += loud * (1.0 - 0.6 * side) / 1.6;
            x[4 + tone] += loud * (1.0 + 0.6 * side) / 1.6;
        }
    }

    /// the tone heard most strongly now, both ears added (of equal tones, the lowest): memory.py's `loudest`
    pub fn loudest_now(&self) -> usize {
        let mut ears = [0.0; 8];
        self.ears(&mut ears);
        let mut best = 0;
        for tone in 1..4 {
            if ears[tone] + ears[4 + tone] > ears[best] + ears[4 + best] {
                best = tone;
            }
        }
        best
    }

    /// the 17 senses: eye (red, green, blue, white), left ear and right ear (4 tones each), 2 whiskers, 3 inside.
    /// predator.py's eye and whiskers are 32-bit numbers, so they are rounded to 32 bits here too.
    /// The memory world adds 3: what is remembered of the sounds on the left, on the right, and of the colour ahead.
    pub fn senses(&self, x: &mut [f64]) {
        let items = self.items();
        let (dist, body, item) = self.ray(0, Some(&items));
        let seen = item.iter().any(|&b| b);
        let col: i32 = if self.recall {
            // memory.py: two things on one cell show the first one's colour
            item.iter().position(|&b| b).map_or(0, |i| self.deal.colour[i] as i32)
        } else {
            // predator.py: their colour numbers are added
            (0..4).map(|i| if item[i] { self.deal.colour[i] as i32 } else { 0 }).sum()
        };
        let dim = (1.0 + dist as f64 / FADE) as f32;
        let light = [seen && col != 1, (body && !seen) || (seen && col == 3), seen && (col == 1 || col == 2), !seen && !body];
        for i in 0..4 {
            x[i] = ((if light[i] { 1.0 } else { 0.0 }) / dim as f64) as f32 as f64;
        }
        self.ears(&mut x[4..12]);
        if self.recall {
            // torch adds four 64-bit numbers as (0 + 2) + (1 + 3) (measured on the machine that made the recordings)
            let m = &self.memory;
            x[17] = (x[4] * m[0] + x[6] * m[2]) + (x[5] * m[1] + x[7] * m[3]);
            x[18] = (x[8] * m[0] + x[10] * m[2]) + (x[9] * m[1] + x[11] * m[3]);
            x[19] = if seen { m[col as usize] / dim as f64 } else { 0.0 };
        }
        x[12] = (1.0 / self.ray(-1, None).0 as f64) as f32 as f64;
        x[13] = (1.0 / self.ray(1, None).0 as f64) as f32 as f64;
        x[14] = self.health / 100.0;
        x[15] = self.felt.max(0.0) / 50.0;
        x[16] = (-self.felt).max(0.0) / 50.0;
    }

    /// turn: -1 left, 0 straight, +1 right. Returns what happened to the snake on this move (EV_ bits).
    pub fn step(&mut self, turn: i32) -> u32 {
        if !self.alive {
            return 0;
        }
        if self.recall {
            self.loudest = self.loudest_now(); // as the senses of this move heard it
        }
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
        for k in 0..3 {
            if e[k] {
                self.count[k] += 1;
            }
        }
        let old = self.health;
        let mut h = old;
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
        let when = if self.t <= 500 { 0 } else if self.t <= 1500 { 1 } else { 2 };
        self.hurt[when][0] += bite as i32;
        self.hurt[when][1] += bump as i32;
        self.lived[when] += 1;
        self.felt = h - old;
        if self.mem_on && self.felt.abs() >= STRONG {
            self.memory[self.loudest] = (self.felt / FULL).clamp(-1.0, 1.0); // one experience overwrites that tone's slot
        }
        self.health = h - DECAY;
        self.stuck = if e[2] { STUCK } else { (self.stuck - 1).max(0) };
        self.length += e[0] as i32 + 2 * e[1] as i32;
        if e[1] {
            self.taken = true;
        }
        self.food = self.place(e[0], self.food);
        self.poison = self.place(e[2], self.poison);
        self.alive = self.health > 0.0; // only hunger kills
        if self.alive {
            self.life += 1;
            self.health_sum += self.health;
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

/// One game of the first Snake: 7 senses that are 0 or 1, food only, death on a wall, on its own body, or by hunger.
pub struct Snake {
    /// the move on which the head entered each cell
    stamp: Vec<i32>,
    pub foods: Vec<u16>,
    pub r: i32,
    pub c: i32,
    pub dir: i32,
    pub t: i32,
    pub length: i32,
    pub score: i32,
    pub hunger: i32,
    pub moves: i32,
    ptr: usize,
    pub food: i32,
    pub alive: bool,
    /// steps toward the food minus steps away from it (snake.py's `near`, the tie-break of its evolution)
    pub near: i32,
}

impl Snake {
    pub fn new(deal: &Deal) -> Snake {
        let mut g = Snake {
            stamp: vec![NEVER; CELLS], foods: deal.seq.clone(), r: S / 2, c: S / 2, dir: deal.dir as i32, t: 0, length: 3, score: 0,
            hunger: 0, moves: 0, ptr: 0, food: 0, alive: true, near: 0,
        };
        g.stamp[(g.r * S + g.c) as usize] = 0;
        g.new_food();
        g
    }
    fn new_food(&mut self) {
        for _ in 0..8 {
            let cand = self.foods[self.ptr % self.foods.len()] as i32;
            self.ptr += 1;
            self.food = cand;
            if self.stamp[cand as usize] <= self.t - self.length {
                break;
            }
        }
    }
    pub fn head(&self) -> i32 {
        self.r * S + self.c
    }
    /// the cell one step to the left (-1), ahead (0) or right (+1), and whether stepping there kills
    fn look(&self, rel: i32) -> (i32, i32, bool) {
        let d = mod4(self.dir + rel) as usize;
        let (r, c) = (self.r + DR[d], self.c + DC[d]);
        if r < 0 || r >= S || c < 0 || c >= S {
            return (r, c, true);
        }
        (r, c, self.stamp[(r * S + c) as usize] > self.t + 1 - self.length)
    }
    fn far(&self) -> i32 {
        (self.food / S - self.r).abs() + (self.food % S - self.c).abs()
    }
    /// the 7 senses, each 0 or 1: wall or body left / ahead / right; food ahead / behind / left / right
    pub fn senses(&self, x: &mut [f64]) {
        let (fr, fc) = (self.food / S - self.r, self.food % S - self.c);
        let (d, d2) = (self.dir as usize, mod4(self.dir + 1) as usize);
        let (fwd, rgt) = (fr * DR[d] + fc * DC[d], fr * DR[d2] + fc * DC[d2]);
        let on = [self.look(-1).2, self.look(0).2, self.look(1).2, fwd > 0, fwd < 0, rgt < 0, rgt > 0];
        for i in 0..7 {
            x[i] = on[i] as u8 as f64;
        }
    }
    pub fn step(&mut self, turn: i32) -> u32 {
        if !self.alive {
            return 0;
        }
        self.dir = mod4(self.dir + turn);
        let (r, c, danger) = self.look(0);
        self.t += 1;
        if danger {
            self.alive = false;
            return EV_BUMPED | EV_DIED;
        }
        let before = self.far();
        self.r = r;
        self.c = c;
        self.stamp[(r * S + c) as usize] = self.t;
        self.moves += 1;
        self.near += before - self.far();
        let mut ev = 0;
        if r * S + c == self.food {
            self.length += 1;
            self.score += 1;
            self.hunger = 0;
            self.new_food();
            ev |= EV_FOOD;
        } else {
            self.hunger += 1;
        }
        self.alive = self.hunger < HUNGER;
        if !self.alive {
            ev |= EV_DIED;
        }
        ev
    }
    pub fn body(&self) -> Vec<i32> {
        body_cells(&self.stamp, self.t - self.length)
    }
}

/// every cell entered after `after`, newest (the head) first
pub(crate) fn body_cells(stamp: &[i32], after: i32) -> Vec<i32> {
    let mut cells: Vec<(i32, i32)> = stamp.iter().enumerate().filter(|(_, &s)| s > after).map(|(i, &s)| (s, i as i32)).collect();
    cells.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    cells.into_iter().map(|(_, i)| i).collect()
}

/// Any of the games, for code that runs them all.
pub enum World {
    Predator(Predator),
    Snake(Snake),
    /// the needs world (needs.rs)
    Needs(crate::needs::Needs),
}

impl World {
    pub fn new(predator: bool, deal: &Deal) -> World {
        if predator { World::Predator(Predator::new(deal)) } else { World::Snake(Snake::new(deal)) }
    }
    /// the memory world; `on`: the memory is written to
    pub fn memory(deal: &Deal, on: bool) -> World {
        World::Predator(Predator::memory_world(deal, on))
    }
    /// the needs world; `on`: the memory is written to
    pub fn needs(deal: &crate::needs::NeedsDeal, on: bool) -> World {
        World::Needs(crate::needs::Needs::new(deal, on))
    }
    pub fn alive(&self) -> bool {
        match self {
            World::Predator(g) => g.alive,
            World::Snake(g) => g.alive,
            World::Needs(g) => g.alive,
        }
    }
    pub fn senses(&self, x: &mut [f64]) {
        match self {
            World::Predator(g) => g.senses(x),
            World::Snake(g) => g.senses(x),
            World::Needs(g) => g.senses(x),
        }
    }
    /// what the last move gave or took (always 0 in the first Snake: it has no health)
    pub fn felt(&self) -> f64 {
        match self {
            World::Predator(g) => g.felt,
            World::Snake(_) => 0.0,
            World::Needs(g) => g.felt,
        }
    }
    pub fn step(&mut self, turn: i32) -> u32 {
        match self {
            World::Predator(g) => g.step(turn),
            World::Snake(g) => g.step(turn),
            World::Needs(g) => g.step(turn),
        }
    }
}
