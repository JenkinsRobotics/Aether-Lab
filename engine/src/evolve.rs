//! Evolution of the worm brain, as `evolve()` in predator.py (and in snake.py for the first Snake): a population,
//! the best kept, every child's numbers taken from two kept parents, the same mutation rates, new games every
//! generation (the same games for every snake), and the champion picked from the kept on games used for nothing else.
//!
//! What differs from Python:
//! - the random numbers are this engine's own (rng.rs), so a run is a new run, not a replay of a torch run;
//! - each snake plays its games on the neuron arithmetic that is tested against the real neuron's recordings
//!   (net.rs), not on predator.py's batched copy;
//! - in the memory world (memory.py) the body's memory and learning synapses are two separate settings here;
//!   memory.py has "memory", "fixed" and "plastic" brains, never a brain with both;
//! - the needs world (needs.py) is selected as needs.py selects: moves lived, ties by min(energy, water) added up;
//! - the brain's size and structure are a setting (`Settings::shape`); Python's is always the 19-neuron worm brain,
//!   which is `Shape::WORM` here and evolves exactly as it did before the setting existed;
//! - the prediction world (prediction.py) evolves here with the same rules, plus two more numbers per brain where
//!   there is a critic: its rate and gamma (each from a short list, redrawn 1 time in 20, as the synapses' rate);
//! - a generation is always followed by breeding, so the run can go on for as long as the caller likes. After
//!   `step()`, the kept snakes of the generation just played are `pop[..kept]`, best first.

use crate::game::{Deal, World, MEMORY_SENSES, MOST_SENSES, PREDATOR_SENSES, SNAKE_SENSES};
use crate::needs::{NeedsDeal, NEEDS_SENSES};
use crate::net::{Arm, Genome, Net, Prediction, Shape, PREDICTION_SENSES};
use crate::rng::{splitmix, Rng};

/// exp(-1 / tau) for predator.py's TAUS = 0.05, 1, 4, 16, 64, 256 ticks (the values Python's math.exp gives)
pub const LEAK_PREDATOR: [f64; 6] =
    [2.061153622438558e-09, 0.36787944117144233, 0.7788007830714049, 0.9394130628134758, 0.9844964370054085, 0.9961013694701175];
/// the same for snake.py's TAUS = 0.05, 1, 2, 4, 8 ticks
pub const LEAK_SNAKE: [f64; 5] = [2.061153622438558e-09, 0.36787944117144233, 0.6065306597126334, 0.7788007830714049, 0.8824969025845955];
pub const RATES: [f64; 4] = [0.25, 0.5, 1.0, 2.0];
pub const FADES: [f64; 4] = [0.0, 0.5, 0.8, 0.9];
/// prediction.py's CRATES and GAMMAS: the critic's learning rates, and how much less a later gain or loss counts
pub const CRATES: [f64; 4] = [0.05, 0.1, 0.2, 0.4];
pub const GAMMAS: [f64; 4] = [0.5, 0.8, 0.9, 0.95];
pub const TICKS: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// true: the predator world; false: the first Snake
    pub predator: bool,
    pub population: usize,
    /// how many of the best are kept and bred from
    pub kept: usize,
    /// games each snake plays every generation
    pub games: usize,
    pub move_cap: u32,
    pub seed: u32,
    /// may sense-to-inter synapses learn during life (predator world only)
    pub plastic: bool,
    /// true: each neuron's leak is evolved; false ("instant"): no neuron holds charge
    pub capacitor: bool,
    /// true: the memory world (the predator world with 20 senses; `predator` is true too)
    pub memory_world: bool,
    /// memory and needs worlds: is the body's memory written to (false: the control, its 3 recall senses stay 0)
    pub memory: bool,
    /// true: the needs world (23 senses, energy and water; `predator` is true too, `memory_world` false)
    pub needs: bool,
    /// the brain's size and structure (`Shape::WORM`: the 19-neuron worm brain)
    pub shape: Shape,
    /// needs world, an easier selection that is NOT needs.py's: ties go by (energy + water) / 2 added up instead of
    /// by min(energy, water), so a meal alone or a drink alone already counts for something
    pub needs_ease: bool,
    /// Some: the prediction world (the predator world with 20 senses and a critic; `predator` is true, the memory
    /// and needs worlds are off, `plastic` follows the arm)
    pub prediction: Option<Arm>,
}

impl Settings {
    /// prediction.py's settings (predator.py's numbers), no-leak neurons, for one of its four arms
    pub fn prediction(seed: u32, arm: Arm) -> Settings {
        Settings { prediction: Some(arm), ..Settings::predator(seed, arm.actor(), false) }
    }
    /// predator.py's settings: 128 snakes, 16 kept, 8 games each, at most 1,500 moves
    pub fn predator(seed: u32, plastic: bool, capacitor: bool) -> Settings {
        Settings { predator: true, population: 128, kept: 16, games: 8, move_cap: 1500, seed, plastic, capacitor, memory_world: false, memory: false, needs: false, shape: Shape::WORM, needs_ease: false, prediction: None }
    }
    /// memory.py's settings (the same numbers as predator.py's), fixed synapses: `memory` true = its "memory"
    /// brains, false = its "fixed" brains
    pub fn memory(seed: u32, memory: bool, capacitor: bool) -> Settings {
        Settings { memory_world: true, memory, ..Settings::predator(seed, false, capacitor) }
    }
    /// needs.py's settings (the same numbers again), fixed synapses: `memory` true = its "memory" brains, false =
    /// its "fixed" brains
    pub fn needs(seed: u32, memory: bool, capacitor: bool) -> Settings {
        Settings { needs: true, memory, ..Settings::predator(seed, false, capacitor) }
    }
    /// snake.py's settings: 128 snakes, 16 kept, 8 games each, at most 2,000 moves
    pub fn snake(seed: u32, capacitor: bool) -> Settings {
        Settings { predator: false, population: 128, kept: 16, games: 8, move_cap: 2000, seed, plastic: false, capacitor, memory_world: false, memory: false, needs: false, shape: Shape::WORM, needs_ease: false, prediction: None }
    }
    /// these settings with another brain shape
    pub fn shaped(mut self, shape: Shape) -> Settings {
        self.shape = shape;
        self
    }
    fn tidy(mut self) -> Settings {
        self.population = self.population.max(2);
        self.kept = self.kept.clamp(1, self.population - 1);
        self.games = self.games.max(1);
        if !self.predator {
            self.prediction = None;
        }
        if let Some(arm) = self.prediction {
            (self.needs, self.memory_world, self.plastic) = (false, false, arm.actor());
        }
        self.plastic &= self.predator;
        self.needs &= self.predator;
        self.needs_ease &= self.needs;
        self.memory_world &= self.predator && !self.needs;
        self.memory &= self.memory_world || self.needs;
        self
    }
    fn senses(&self) -> usize {
        if self.prediction.is_some() {
            PREDICTION_SENSES
        } else if self.needs {
            NEEDS_SENSES
        } else if self.memory_world {
            MEMORY_SENSES
        } else if self.predator {
            PREDATOR_SENSES
        } else {
            SNAKE_SENSES
        }
    }
    fn taus(&self) -> u32 {
        if self.predator { LEAK_PREDATOR.len() as u32 } else { LEAK_SNAKE.len() as u32 }
    }
}

/// One snake's genes, as evolution holds them (time constant, rate and fade as a choice from a short list).
#[derive(Clone, Debug, PartialEq)]
pub struct Genes {
    pub win: Vec<i8>,
    pub wrec: Vec<i8>,
    pub thr: Vec<f64>,
    pub bias: Vec<f64>,
    pub tau: Vec<u8>,
    pub plastic: Vec<u8>,
    /// index into RATES, or -1 for a fixed brain
    pub rate: i8,
    pub fade: u8,
    /// prediction world, arms with a critic: indexes into CRATES and GAMMAS; otherwise -1
    pub critic_rate: i8,
    pub gamma: i8,
}

impl Genes {
    pub fn genome(&self, s: &Settings) -> Genome {
        let leak = self.tau.iter().map(|&t| if s.predator { LEAK_PREDATOR[t as usize] } else { LEAK_SNAKE[t as usize] }).collect();
        Genome {
            predator: s.predator, memory_world: s.memory_world, needs: s.needs, memory: s.memory, shape: s.shape, win: self.win.clone(), wrec: self.wrec.clone(), thr: self.thr.clone(), bias: self.bias.clone(), leak,
            plastic: self.plastic.clone(), rate: if self.rate >= 0 { RATES[self.rate as usize] } else { 0.0 },
            fade: FADES[self.fade as usize], ticks: TICKS,
            prediction: s.prediction.map(|arm| Prediction {
                arm,
                critic_rate: if self.critic_rate >= 0 { CRATES[self.critic_rate as usize] } else { 0.0 },
                gamma: if self.gamma >= 0 { GAMMAS[self.gamma as usize] } else { 0.0 },
            }),
        }
    }
}

/// the seed of game `k` of generation `generation` of the run with seed `seed`: `Deal::random` of it is that game
pub fn game_seed(seed: u32, generation: u32, k: u32) -> u32 {
    let mut x = ((seed as u64) << 32 | generation as u64) ^ ((k as u64) << 48) ^ 0x6A09_E667_F3BC_C908;
    splitmix(&mut x) as u32
}

/// One snake plays one game of its brain's kind. -> (what is selected, the tie-break, moves played):
/// predator and memory worlds: moves lived, health added up; first Snake: food eaten, steps toward the food minus
/// steps away.
pub fn play(net: &mut Net, deal: &Deal, move_cap: u32) -> (f64, f64, u32) {
    let world = net.g.world(deal);
    run(net, world, move_cap, false)
}

/// One snake plays one game of the needs world. -> (moves lived, min(energy, water) added up, moves played)
pub fn play_needs(net: &mut Net, deal: &NeedsDeal, move_cap: u32) -> (f64, f64, u32) {
    play_needs_by(net, deal, move_cap, false)
}

/// The same; `ease`: the tie-break is (energy + water) / 2 added up (`Settings::needs_ease`).
pub fn play_needs_by(net: &mut Net, deal: &NeedsDeal, move_cap: u32, ease: bool) -> (f64, f64, u32) {
    let world = net.g.needs_world(deal);
    run(net, world, move_cap, ease)
}

fn run(net: &mut Net, mut world: World, move_cap: u32, ease: bool) -> (f64, f64, u32) {
    let mut x = [0.0f64; MOST_SENSES];
    net.reset();
    let mut moves = 0;
    while moves < move_cap && world.alive() {
        world.senses(&mut x);
        let turn = net.step(&x, world.felt());
        world.step(turn);
        moves += 1;
    }
    match world {
        World::Predator(g) => (g.life as f64, g.health_sum, moves),
        World::Snake(g) => (g.score as f64, g.near as f64, moves),
        World::Needs(g) => (g.life as f64, if ease { g.both_sum } else { g.need_sum }, moves),
    }
}

/// the games of a generation: the same for every snake
enum Deals {
    Plain(Vec<Deal>),
    Needs(Vec<NeedsDeal>),
}

impl Deals {
    /// `n` games of the settings' kind, game k dealt from `seed_of(k)`
    fn random(s: &Settings, n: usize, seed_of: impl Fn(u32) -> u32) -> Deals {
        if s.needs {
            Deals::Needs((0..n as u32).map(|k| NeedsDeal::random(seed_of(k))).collect())
        } else {
            Deals::Plain((0..n as u32).map(|k| Deal::random(seed_of(k))).collect())
        }
    }
}

/// every snake of `pop` on the same `deals` -> per snake (mean of what is selected, mean tie-break), and moves played
fn play_all(pop: &[Genes], s: &Settings, deals: &Deals, move_cap: u32) -> (Vec<(f64, f64)>, u64) {
    let mut moves = 0u64;
    let scores = pop
        .iter()
        .map(|genes| {
            let mut net = Net::new(genes.genome(s));
            let (mut a, mut b) = (0.0, 0.0);
            let mut add = |(x, y, m): (f64, f64, u32)| {
                a += x;
                b += y;
                moves += m as u64;
            };
            let n = match deals {
                Deals::Plain(list) => {
                    list.iter().for_each(|deal| add(play(&mut net, deal, move_cap)));
                    list.len()
                }
                Deals::Needs(list) => {
                    list.iter().for_each(|deal| add(play_needs_by(&mut net, deal, move_cap, s.needs_ease)));
                    list.len()
                }
            };
            (a / n as f64, b / n as f64)
        })
        .collect();
    (scores, moves)
}

/// what one generation measured
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Report {
    /// generations played so far
    pub generation: u32,
    /// the best snake of this generation: its mean moves lived (predator world) or mean food eaten (first Snake)
    pub best: f64,
    /// the same, mean of the whole population
    pub average: f64,
    /// the highest `best` of any generation so far
    pub best_yet: f64,
    /// game moves played in this generation, all snakes and games together
    pub moves: u64,
}

/// how many wires evolution may set in a brain of this shape reading `senses` senses (the size of its search)
pub fn wires(shape: &Shape, senses: usize) -> usize {
    let h = shape.h();
    (0..h).filter(|&i| shape.reads_sense(i)).count() * senses + (0..h).map(|i| (0..h).filter(|&k| shape.reads(i, k)).count()).sum::<usize>()
}

pub struct Evolution {
    pub s: Settings,
    pub pop: Vec<Genes>,
    pub generation: u32,
    pub last: Report,
    rng: Rng,
}

impl Evolution {
    pub fn new(s: Settings) -> Evolution {
        let s = s.tidy();
        let mut g = Rng::new(0xE501_0000_0000_0000 ^ s.seed as u64);
        let e = s.senses();
        let (h, inter, shape) = (s.shape.h(), s.shape.inter, s.shape);
        let critic = s.prediction.is_some_and(|arm| arm.critic());
        let pop = (0..s.population)
            .map(|_| Genes {
                win: (0..h * e).map(|j| if shape.reads_sense(j / e) { g.wire() } else { 0 }).collect(),
                wrec: (0..h * h).map(|j| if shape.reads(j / h, j % h) { g.wire() } else { 0 }).collect(),
                thr: vec![1.0; h],
                bias: vec![0.0; h],
                tau: (0..h).map(|_| if s.capacitor { g.below(s.taus()) as u8 } else { 0 }).collect(),
                plastic: (0..inter * e).map(|_| if s.plastic { g.below(2) as u8 } else { 0 }).collect(),
                rate: if s.plastic { g.below(RATES.len() as u32) as i8 } else { -1 },
                fade: g.below(FADES.len() as u32) as u8,
                critic_rate: if critic { g.below(CRATES.len() as u32) as i8 } else { -1 },
                gamma: if critic { g.below(GAMMAS.len() as u32) as i8 } else { -1 },
            })
            .collect();
        Evolution { s, pop, generation: 0, last: Report { generation: 0, best: 0.0, average: 0.0, best_yet: 0.0, moves: 0 }, rng: g }
    }

    /// Play one generation, then breed the next. After it, `pop[0]` is the best snake of the generation just played.
    pub fn step(&mut self) -> Report {
        let s = self.s;
        let deals = Deals::random(&s, s.games, |k| game_seed(s.seed, self.generation, k));
        let (scores, moves) = play_all(&self.pop, &s, &deals, s.move_cap);
        // predator world: moves lived, ties by mean health (needs world: by min(energy, water)). First Snake: food,
        // ties by steps toward the food.
        let fit: Vec<f64> = scores.iter().map(|&(a, b)| if s.predator { a + 0.1 * b / 100.0 } else { a + 0.002 * b }).collect();
        let mut order: Vec<usize> = (0..s.population).collect();
        order.sort_by(|&i, &j| fit[j].total_cmp(&fit[i])); // a stable sort: equal snakes keep their order
        let best = scores[order[0]].0;
        let average = scores.iter().map(|x| x.0).sum::<f64>() / s.population as f64;

        let elite: Vec<Genes> = order[..s.kept].iter().map(|&i| self.pop[i].clone()).collect();
        let g = &mut self.rng;
        let e = s.senses();
        let (h, inter, shape) = (s.shape.h(), s.shape.inter, s.shape);
        let mut next = elite.clone();
        for _ in s.kept..s.population {
            let (a, b) = (&elite[g.below(s.kept as u32) as usize], &elite[g.below(s.kept as u32) as usize]);
            let mut kid = a.clone(); // each number from one of two kept parents
            for j in 0..h * e {
                if g.chance(0.5) { kid.win[j] = b.win[j]; }
                if g.chance(0.03) { kid.win[j] = g.wire(); }
                if !shape.reads_sense(j / e) { kid.win[j] = 0; }
            }
            for j in 0..h * h {
                if g.chance(0.5) { kid.wrec[j] = b.wrec[j]; }
                if g.chance(0.03) { kid.wrec[j] = g.wire(); }
                if !shape.reads(j / h, j % h) { kid.wrec[j] = 0; }
            }
            for i in 0..h {
                if g.chance(0.5) { kid.thr[i] = b.thr[i]; }
                if g.chance(0.2) { kid.thr[i] *= libm::exp(0.15 * g.gauss()); } // 1 number in 5 is nudged
                kid.thr[i] = kid.thr[i].clamp(0.05, 20.0);
                if g.chance(0.5) { kid.bias[i] = b.bias[i]; }
                if g.chance(0.2) { kid.bias[i] += 0.15 * g.gauss(); }
                if g.chance(0.5) { kid.tau[i] = b.tau[i]; }
                if s.capacitor && g.chance(0.03) { kid.tau[i] = g.below(s.taus()) as u8; }
            }
            for j in 0..inter * e {
                if g.chance(0.5) { kid.plastic[j] = b.plastic[j]; }
                if s.plastic && g.chance(0.03) { kid.plastic[j] = 1 - kid.plastic[j]; }
            }
            if g.chance(0.5) { kid.rate = b.rate; }
            if s.plastic && g.chance(0.05) { kid.rate = g.below(RATES.len() as u32) as i8; }
            if g.chance(0.5) { kid.fade = b.fade; }
            if g.chance(0.05) { kid.fade = g.below(FADES.len() as u32) as u8; }
            if s.prediction.is_some_and(|arm| arm.critic()) {
                if g.chance(0.5) { kid.critic_rate = b.critic_rate; }
                if g.chance(0.05) { kid.critic_rate = g.below(CRATES.len() as u32) as i8; }
                if g.chance(0.5) { kid.gamma = b.gamma; }
                if g.chance(0.05) { kid.gamma = g.below(GAMMAS.len() as u32) as i8; }
            }
            next.push(kid);
        }
        self.pop = next;
        self.generation += 1;
        self.last = Report { generation: self.generation, best, average, best_yet: if self.generation == 1 { best } else { self.last.best_yet.max(best) }, moves };
        self.last
    }

    /// the best snake of the generation just played (before any generation: the first random snake)
    pub fn best(&self) -> Genome {
        self.pop[0].genome(&self.s)
    }

    /// The champion, as Python picks it: of the kept snakes of the generation just played, the one with the best
    /// mean on `games` games that evolution never used (predator.py: 64 games of 3,000 moves; snake.py: 64 of 6,000).
    pub fn champion(&self, games: usize, move_cap: u32, seed: u32) -> Genome {
        let deals = Deals::random(&self.s, games.max(1), |k| game_seed(seed, u32::MAX, k));
        let (scores, _) = play_all(&self.pop[..self.s.kept], &self.s, &deals, move_cap);
        let mut i = 0;
        for (k, sc) in scores.iter().enumerate() {
            if sc.0 > scores[i].0 { i = k; }
        }
        self.pop[i].genome(&self.s)
    }
}
