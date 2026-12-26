//! The worm brain ("steady band" neurons: leaky charge, output -1 / 0 / +1) and the plastic synapse rule. A brain
//! has a `Shape`: how many inter and command neurons, and how they may be wired. `Shape::WORM` is the 19-neuron
//! worm brain every game started with (12 inter, 6 command, 1 motor); the constants below are its numbers.
//!
//! It follows the real Universal neuron as predator.py's `play_real` and snake.py's `play_real` run it, written from
//! the tested TypeScript ports (src/worm/life.ts `Brain`, src/worm/worm.ts `Brain`) with every sum in their order.

pub const INTER: usize = 12;
pub const COMMAND: usize = 6;
pub const H: usize = INTER + COMMAND + 1;
pub const MOTOR: usize = H - 1;
pub const S_IN: f64 = 1.5;
pub const S_REC: f64 = 1.5;

/// torch.round: halves go to the even whole number.
pub fn round_even(v: f64) -> f64 {
    v.round_ties_even()
}

/// How a brain's neurons may be wired.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Structure {
    /// inter neurons read the senses; command neurons read inter neurons and each other; the motor reads command
    Worm,
    /// the worm with one more layer: inter read the senses, MIDDLE neurons read inter, command neurons read middle
    /// neurons and each other, the motor reads command
    Deep,
    /// every neuron may read every sense and every neuron (itself included)
    Dense,
    /// the worm with its command layer cut into `loops` separate loops: a command neuron reads the inter neurons and
    /// the command neurons of its own loop only; the motor reads every command neuron
    Modular,
}

impl Structure {
    pub fn from_number(n: u32) -> Option<Structure> {
        [Structure::Worm, Structure::Deep, Structure::Dense, Structure::Modular].get(n as usize).copied()
    }
    pub fn number(self) -> u32 {
        self as u32
    }
    pub fn name(self) -> &'static str {
        ["worm", "deep", "dense", "modular"][self as usize]
    }
}

/// A brain's size and structure. Neurons are numbered inter first, then (deep only) middle, then command, then the
/// motor neuron, which is always the last one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub inter: usize,
    pub command: usize,
    /// motor neurons: 1 (the only number there is for now)
    pub motor: usize,
    pub structure: Structure,
    /// deep: neurons in the middle layer; every other structure: 0
    pub middle: usize,
    /// modular: how many separate loops the command layer is cut into; every other structure: 1
    pub loops: usize,
}

/// the most neurons a brain may have
pub const MOST_NEURONS: usize = 1024;

impl Shape {
    /// the 19-neuron worm brain every game started with
    pub const WORM: Shape = Shape { inter: INTER, command: COMMAND, motor: 1, structure: Structure::Worm, middle: 0, loops: 1 };

    /// `middle` counts only for deep (0 = as many as command neurons), `loops` only for modular (0 = 1 loop).
    pub fn new(inter: usize, command: usize, structure: Structure, middle: usize, loops: usize) -> Shape {
        Shape {
            inter, command, motor: 1, structure,
            middle: if structure == Structure::Deep { if middle == 0 { command } else { middle } } else { 0 },
            loops: if structure == Structure::Modular { loops.max(1) } else { 1 },
        }
    }
    /// neurons in the brain
    pub fn h(&self) -> usize {
        self.inter + self.middle + self.command + self.motor
    }
    /// the motor neuron's number
    pub fn motor_at(&self) -> usize {
        self.h() - 1
    }
    /// the first command neuron's number
    pub fn command_at(&self) -> usize {
        self.inter + self.middle
    }
    /// which loop command neuron `i` (a neuron number) is in
    pub fn loop_of(&self, i: usize) -> usize {
        (i - self.command_at()) * self.loops / self.command
    }
    /// may neuron `i` read the senses
    pub fn reads_sense(&self, i: usize) -> bool {
        self.structure == Structure::Dense || i < self.inter
    }
    /// may neuron `i` read neuron `k`
    pub fn reads(&self, i: usize, k: usize) -> bool {
        let (c0, c1) = (self.command_at(), self.command_at() + self.command);
        let (command_i, command_k) = ((c0..c1).contains(&i), (c0..c1).contains(&k));
        if i >= c1 {
            return self.structure == Structure::Dense || command_k; // the motor
        }
        match self.structure {
            Structure::Worm => command_i && k < c1,
            Structure::Deep => (i >= self.inter && i < c0 && k < self.inter) || (command_i && k >= self.inter && k < c1),
            Structure::Dense => true,
            Structure::Modular => command_i && (k < c0 || (command_k && self.loop_of(i) == self.loop_of(k))),
        }
    }
    pub fn check(&self) -> Result<(), String> {
        if self.motor != 1 {
            return Err("a brain has 1 motor neuron".into());
        }
        if self.inter == 0 || self.command == 0 || self.h() > MOST_NEURONS {
            return Err(format!("a brain needs at least 1 inter and 1 command neuron and at most {MOST_NEURONS} neurons"));
        }
        if (self.structure == Structure::Deep) != (self.middle > 0) {
            return Err("a deep brain has a middle layer, and only a deep brain".into());
        }
        if self.loops == 0 || self.loops > self.command || (self.loops != 1 && self.structure != Structure::Modular) {
            return Err("a modular brain has 1 loop or more, at most one per command neuron; every other brain has 1".into());
        }
        Ok(())
    }
}

/// The arms of the prediction world (labs/games-worm/ep07_prediction/prediction.py).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    /// nothing learns; senses 17-19 read 0
    Fixed,
    /// the critic learns a prediction and the brain senses it; no synapse of the brain changes
    Critic,
    /// the critic learns, and its surprise teaches the plastic synapses
    CriticActor,
    /// episode 3's plasticity: the raw gain / loss teaches the plastic synapses; no critic, senses 17-19 read 0
    RawReward,
}

impl Arm {
    pub fn from_number(n: u32) -> Option<Arm> {
        [Arm::Fixed, Arm::Critic, Arm::CriticActor, Arm::RawReward].get(n as usize).copied()
    }
    pub fn number(self) -> u32 {
        self as u32
    }
    /// prediction.py's name for it
    pub fn name(self) -> &'static str {
        ["fixed", "critic", "critic + actor", "raw reward"][self as usize]
    }
    pub fn critic(self) -> bool {
        matches!(self, Arm::Critic | Arm::CriticActor)
    }
    /// may sense-to-inter synapses change during life
    pub fn actor(self) -> bool {
        matches!(self, Arm::CriticActor | Arm::RawReward)
    }
}

/// The prediction world's learning mechanism, as a part of a brain (prediction.py's docstring has the equations).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prediction {
    pub arm: Arm,
    /// how fast the critic's weights move (0 where there is no critic)
    pub critic_rate: f64,
    /// how much less a later gain or loss counts in the prediction (0 where there is no critic)
    pub gamma: f64,
}

/// the prediction world: the predator world's 17 senses, then the prediction and the surprise's two signs
pub const PREDICTION_SENSES: usize = 20;
/// the senses the critic reads: the predator world's
pub const WORLD_SENSES: usize = 17;
/// a critic weight is kept to -W_MAX .. +W_MAX
pub const W_MAX: f64 = 4.0;

/// What makes one brain.
#[derive(Clone, Debug, PartialEq)]
pub struct Genome {
    /// true: the predator world's brain (17 senses, motor = sign of the summed output, may be plastic).
    /// false: the first Snake's brain (7 senses, motor = the output after the last tick).
    pub predator: bool,
    /// true: the memory world's brain (`predator` is true too; 20 senses, the last 3 read the body's memory)
    pub memory_world: bool,
    /// true: the needs world's brain (`predator` is true too, `memory_world` is false; 23 senses, the last 3 read the
    /// body's 5-slot memory)
    pub needs: bool,
    /// memory and needs worlds: is the body's memory written to (false: the 3 recall senses stay 0). Not a part of the neurons.
    pub memory: bool,
    /// the brain's size and structure (`Shape::WORM`: the 19-neuron worm brain). Below, h = `shape.h()` neurons.
    pub shape: Shape,
    /// win[neuron * senses + sense]: -1 / 0 / +1
    pub win: Vec<i8>,
    /// wrec[neuron * h + from]: -1 / 0 / +1
    pub wrec: Vec<i8>,
    /// h numbers
    pub thr: Vec<f64>,
    pub bias: Vec<f64>,
    /// exp(-1 / time constant)
    pub leak: Vec<f64>,
    /// plastic[inter * senses + sense]: 1 where the sense-to-inter synapse may learn during life
    pub plastic: Vec<u8>,
    /// learning rate; 0 = a fixed brain
    pub rate: f64,
    /// how much of a synapse's "was busy" trace is left a move later
    pub fade: f64,
    /// neuron ticks per game move
    pub ticks: u32,
    /// Some: the prediction world's brain (`predator` is true, `memory_world` and `needs` false; 20 senses, the last
    /// 3 are the critic's prediction and its surprise, worked out by `Net`). None: every other game.
    pub prediction: Option<Prediction>,
}

impl Genome {
    pub fn senses(&self) -> usize {
        if self.prediction.is_some() {
            PREDICTION_SENSES
        } else if self.needs {
            crate::needs::NEEDS_SENSES
        } else if self.memory_world {
            crate::game::MEMORY_SENSES
        } else if self.predator {
            crate::game::PREDATOR_SENSES
        } else {
            crate::game::SNAKE_SENSES
        }
    }
    /// a new needs-world game (for a brain whose `needs` is true)
    pub fn needs_world(&self, deal: &crate::needs::NeedsDeal) -> crate::game::World {
        crate::game::World::needs(deal, self.memory)
    }
    /// a new game of this brain's kind (not the needs world: its deal is a `NeedsDeal`, see `needs_world`)
    pub fn world(&self, deal: &crate::game::Deal) -> crate::game::World {
        if self.memory_world { crate::game::World::memory(deal, self.memory) } else { crate::game::World::new(self.predator, deal) }
    }
    /// a message when the lists have the wrong sizes, a weight is not -1 / 0 / +1, or a wire is outside the structure
    pub fn check(&self) -> Result<(), String> {
        let e = self.senses();
        self.shape.check()?;
        let (h, inter) = (self.shape.h(), self.shape.inter);
        if (self.memory_world || self.needs) && !self.predator {
            return Err("the memory and needs worlds' brains are predator-world brains".into());
        }
        if self.memory_world && self.needs {
            return Err("a brain is of the memory world or of the needs world, not both".into());
        }
        if self.prediction.is_some() && (!self.predator || self.memory_world || self.needs) {
            return Err("the prediction world's brain is a predator-world brain with no body memory".into());
        }
        if self.win.len() != h * e {
            return Err(format!("win needs {} numbers ({h} neurons x {e} senses), got {}", h * e, self.win.len()));
        }
        if self.wrec.len() != h * h {
            return Err(format!("wrec needs {} numbers, got {}", h * h, self.wrec.len()));
        }
        for (name, list) in [("thr", &self.thr), ("bias", &self.bias), ("leak", &self.leak)] {
            if list.len() != h {
                return Err(format!("{name} needs {h} numbers, got {}", list.len()));
            }
        }
        if self.plastic.len() != inter * e {
            return Err(format!("plastic needs {} numbers ({inter} inter neurons x {e} senses), got {}", inter * e, self.plastic.len()));
        }
        if self.win.iter().chain(&self.wrec).any(|w| !(-1..=1).contains(w)) {
            return Err("every weight must be -1, 0 or +1".into());
        }
        if self.ticks == 0 {
            return Err("ticks must be at least 1".into());
        }
        Ok(())
    }
    /// the first wire that the brain's structure does not allow: (to neuron, from, is `from` a sense), or None.
    /// (`check` does not ask this: the worm brains shipped before shapes existed are played as they are.)
    pub fn stray_wire(&self) -> Option<(usize, usize, bool)> {
        let (e, h) = (self.senses(), self.shape.h());
        for i in 0..h {
            if let Some(s) = (0..e).find(|&s| self.win[i * e + s] != 0 && !self.shape.reads_sense(i)) {
                return Some((i, s, true));
            }
            if let Some(k) = (0..h).find(|&k| self.wrec[i * h + k] != 0 && !self.shape.reads(i, k)) {
                return Some((i, k, false));
            }
        }
        None
    }
}

/// One brain's state while it plays: every neuron's charge and output, and what its plastic synapses have learned.
///
/// How the sums are laid out for speed, without changing a single bit of any result:
/// - sense sums run sense by sense for all neurons at once, so each neuron still adds its senses in order
///   0, 1, 2 ... (a wire of weight 0 adds exactly 0);
/// - neuron-to-neuron sums are counted: weights and outputs are all -1 / 0 / +1, so the sum is a small whole
///   number whichever way it is added up;
/// - a sense that is exactly 0 adds exactly 0 to every sum, so it is skipped;
/// - only synapses that may learn are updated: every other one's learned amount stays 0. A synapse's "was busy"
///   trace is left alone while it is 0 and its neuron's output is 0 (it would stay 0).
pub struct Net {
    pub g: Genome,
    e: usize,
    /// neurons, inter neurons, the motor neuron's number
    h: usize,
    inter: usize,
    motor: usize,
    /// 64-bit words that hold one bit per neuron
    words: usize,
    /// wt[sense * h + neuron]: the sense-to-neuron wires
    wt: Vec<f64>,
    /// the neurons after this one read no sense (the inter neurons in the worm wiring: only they read senses)
    readers: usize,
    /// per neuron [word * h + neuron]: the neurons it reads with weight +1, and with -1, as bits, 64 source
    /// neurons to a word
    rec_plus: Vec<u64>,
    rec_minus: Vec<u64>,
    /// every neuron that reads a neuron is one of neurons wired.0 .. wired.1
    wired: (usize, usize),
    /// 1 - leak
    gain: Vec<f64>,
    pub v: Vec<f64>,
    pub z: Vec<f64>,
    /// per sense-to-inter synapse [inter * senses + sense]: the learned amount, and how busy it just was
    pub acc: Vec<f64>,
    pub trace: Vec<f64>,
    /// dwt[sense * inter neurons + inter]: the synapse's weight now minus the weight it was born with
    dwt: Vec<f64>,
    /// does this brain learn during life
    pub on: bool,
    /// the synapses that may learn, inter neuron by inter neuron: (synapse, its sense)
    syn: Vec<(u32, u32)>,
    /// syn[syn_at[i]..syn_at[i + 1]] are inter neuron i's
    syn_at: Vec<usize>,
    /// per inter neuron: may any of its traces be other than 0
    busy: Vec<bool>,
    /// how many synapses hold a changed weight now (while 0, the extra input line adds nothing and is skipped)
    live: usize,
    /// work space of `step` for a brain of more than 64 neurons: what does not change from tick to tick, and what
    /// the plastic synapses add
    drive: Vec<f64>,
    extra: Vec<f64>,
    /// the prediction world: the critic's weights, one per world sense, and its fading average of those senses
    pub w: Vec<f64>,
    ctrace: Vec<f64>,
    /// the last move's prediction, surprise and r (what the move before it gave or took, / 50)
    pub p: f64,
    pub delta: f64,
    pub r: f64,
    /// the prediction of the move before
    before: f64,
    /// moves played this life, and the move from which nothing is learned any more
    moves: u32,
    pub learn_until: u32,
}

impl Net {
    /// `g` must pass `Genome::check`.
    pub fn new(g: Genome) -> Net {
        let e = g.senses();
        let (h, inter) = (g.shape.h(), g.shape.inter);
        let words = h.div_ceil(64);
        let mut wt = vec![0.0; e * h];
        let (mut rec_plus, mut rec_minus) = (vec![0u64; h * words], vec![0u64; h * words]);
        for i in 0..h {
            for s in 0..e {
                wt[s * h + i] = g.win[i * e + s] as f64;
            }
            for k in 0..h {
                match g.wrec[i * h + k] {
                    1 => rec_plus[k / 64 * h + i] |= 1 << (k % 64),
                    -1 => rec_minus[k / 64 * h + i] |= 1 << (k % 64),
                    _ => {}
                }
            }
        }
        let on = g.predator && g.rate > 0.0 && g.plastic.iter().any(|&p| p > 0);
        let n = inter * e;
        let (mut syn, mut syn_at) = (vec![], vec![0; inter + 1]);
        for i in 0..inter {
            if on {
                syn.extend((0..e).filter(|&s| g.plastic[i * e + s] > 0).map(|s| ((i * e + s) as u32, s as u32)));
            }
            syn_at[i + 1] = syn.len();
        }
        let readers = (0..h).rev().find(|&i| g.win[i * e..(i + 1) * e].iter().any(|&w| w != 0)).map_or(0, |i| i + 1);
        let gain = g.leak.iter().map(|l| 1.0 - l).collect();
        let reads = |i: &usize| g.wrec[i * h..(i + 1) * h].iter().any(|&w| w != 0);
        let wired = ((0..h).find(reads).unwrap_or(0), (0..h).rev().find(reads).map_or(0, |i| i + 1));
        Net {
            e, h, inter, motor: g.shape.motor_at(), words, wt, readers, rec_plus, rec_minus, wired, gain, v: vec![0.0; h], z: vec![0.0; h], acc: vec![0.0; n],
            trace: vec![0.0; n], dwt: vec![0.0; n], on, syn, syn_at, busy: vec![false; inter], live: 0, drive: vec![0.0; h],
            extra: vec![0.0; inter], w: vec![0.0; WORLD_SENSES], ctrace: vec![0.0; WORLD_SENSES], p: 0.0, delta: 0.0, r: 0.0, before: 0.0, moves: 0,
            learn_until: u32::MAX, g,
        }
    }

    /// back to a newborn: no charge, nothing learned
    pub fn reset(&mut self) {
        self.v.fill(0.0);
        self.z.fill(0.0);
        if self.on {
            self.acc.fill(0.0);
            self.trace.fill(0.0);
            self.dwt.fill(0.0);
            self.busy.fill(false);
            self.live = 0;
        }
        if self.g.prediction.is_some() {
            self.w.fill(0.0);
            self.ctrace.fill(0.0);
            (self.p, self.delta, self.r, self.before, self.moves) = (0.0, 0.0, 0.0, 0.0, 0);
        }
    }

    /// One game move: `ticks` neuron ticks on senses `x`, then the learning rule with `felt` (what the last move
    /// gave or took). Every neuron reads the others' outputs of the tick before. Returns the turn: -1 / 0 / +1.
    ///
    /// The prediction world: `x` holds the 17 world senses; the critic works out the prediction and the surprise,
    /// the brain reads them as senses 17-19 (`sensed`), and surprise teaches (prediction.py's steps 1 to 6).
    pub fn step(&mut self, x: &[f64], felt: f64) -> i32 {
        match self.g.prediction {
            Some(pr) => self.step_predicting(x, felt, pr),
            None => self.act(x, felt / 50.0, true),
        }
    }

    fn step_predicting(&mut self, x: &[f64], felt: f64, pr: Prediction) -> i32 {
        let mut xs = [0.0f64; PREDICTION_SENSES];
        xs[..WORLD_SENSES].copy_from_slice(&x[..WORLD_SENSES]);
        self.r = felt / 50.0;
        if pr.arm.critic() {
            let mut p = 0.0;
            for e in 0..WORLD_SENSES {
                p += self.w[e] * xs[e]; // added in this order, as prediction.py adds them
            }
            self.p = p;
            self.delta = self.r + pr.gamma * p - self.before;
        }
        xs[WORLD_SENSES..].copy_from_slice(&self.sensed());
        let learn = self.moves < self.learn_until;
        let turn = self.act(&xs, if pr.arm == Arm::CriticActor { self.delta } else { self.r }, learn);
        if pr.arm.critic() {
            if learn {
                let push = pr.critic_rate * self.delta;
                for e in 0..WORLD_SENSES {
                    self.w[e] = (self.w[e] + push * self.ctrace[e]).clamp(-W_MAX, W_MAX);
                }
            }
            let fade = self.g.fade;
            for e in 0..WORLD_SENSES {
                self.ctrace[e] = fade * self.ctrace[e] + (1.0 - fade) * xs[e];
            }
            self.before = self.p;
        }
        self.moves += 1;
        turn
    }

    /// the prediction world's senses 17-19 on the last move: the prediction kept to -1 .. +1, and the surprise's
    /// positive and negative parts, each kept to 0 .. 1
    pub fn sensed(&self) -> [f64; 3] {
        [self.p.clamp(-1.0, 1.0), self.delta.clamp(0.0, 1.0), (-self.delta).clamp(0.0, 1.0)]
    }

    /// The ticks of one move on senses `x`, then the plastic synapses' rule with the teaching signal `teach` (what
    /// the last move gave or took / 50; the prediction world's critic + actor arm: the surprise). `learn` false: no
    /// learned amount changes (the synapses' traces go on).
    fn act(&mut self, x: &[f64], teach: f64, learn: bool) -> i32 {
        let x = &x[..self.e];
        let motor = if self.words == 1 { self.ticks_small(x) } else { self.ticks_large(x) };
        let (g, inter) = (&self.g, self.inter);
        if self.on {
            if teach != 0.0 && learn {
                // (when the move gave and took nothing, the learned amounts do not change)
                let push = g.rate * teach;
                self.live = 0;
                for i in 0..inter {
                    for &(j, s) in &self.syn[self.syn_at[i]..self.syn_at[i + 1]] {
                        let j = j as usize;
                        if self.busy[i] {
                            // (a trace of 0 leaves the learned amount as it is)
                            self.acc[j] = (self.acc[j] + push * self.trace[j] * g.plastic[j] as f64).clamp(-2.0, 2.0);
                        }
                        let base = g.win[j] as f64;
                        let d = round_even(base + self.acc[j]).clamp(-1.0, 1.0) - base;
                        self.dwt[s as usize * inter + i] = d;
                        self.live += (d != 0.0) as usize;
                    }
                }
            }
            for i in 0..inter {
                let zi = self.z[i];
                if zi == 0.0 && !self.busy[i] {
                    continue; // fade * 0 + 0 * sense = 0
                }
                self.busy[i] = zi != 0.0 || g.fade != 0.0;
                for &(j, s) in &self.syn[self.syn_at[i]..self.syn_at[i + 1]] {
                    self.trace[j as usize] = g.fade * self.trace[j as usize] + zi * x[s as usize];
                }
            }
        }
        if g.predator { motor.signum() } else { self.z[self.motor] as i32 }
    }

    /// The ticks of one move for a brain of at most 64 neurons (the 19-neuron brain's path): every neuron's output
    /// fits one word of bits, and the sums are kept in this function's own small lists. -> the motor's outputs added up
    fn ticks_small(&mut self, x: &[f64]) -> i32 {
        // one loop for every size; naming the 19-neuron brain's size lets the compiler lay its loops out flat
        match self.h {
            H => self.ticks_small_of(x, H),
            h => self.ticks_small_of(x, h),
        }
    }
    #[inline(always)]
    fn ticks_small_of(&mut self, x: &[f64], h: usize) -> i32 {
        let inter = self.inter;
        let g = &self.g;
        let (mut a, mut drive, mut v) = ([0.0f64; 64], [0.0f64; 64], [0.0f64; 64]);
        let readers = self.readers;
        for (col, &xv) in self.wt.chunks_exact(h).zip(x) {
            if xv != 0.0 {
                for i in 0..readers {
                    a[i] += col[i] * xv;
                }
            }
        }
        if self.live > 0 {
            // the extra input line: what each inter neuron's plastic synapses add or remove
            let mut extra = [0.0f64; 64];
            for (col, &xv) in self.dwt.chunks_exact(inter).zip(x) {
                if xv != 0.0 {
                    for i in 0..inter {
                        extra[i] += col[i] * xv;
                    }
                }
            }
            for i in 0..inter {
                a[i] += extra[i];
            }
        }
        let (thr, leak, bias, gain) = (&g.thr[..h], &g.leak[..h], &g.bias[..h], &self.gain[..h]);
        let (rec_plus, rec_minus) = (&self.rec_plus[..h], &self.rec_minus[..h]);
        for i in 0..h {
            drive[i] = if g.predator { S_IN * a[i] + bias[i] } else { S_IN * a[i] }; // what does not change from tick to tick
        }
        v[..h].copy_from_slice(&self.v[..h]);
        let (mut zp, mut zm) = (0u64, 0u64); // the neurons whose output is +1, and -1, as bits
        for i in 0..h {
            zp |= ((self.z[i] > 0.0) as u64) << i;
            zm |= ((self.z[i] < 0.0) as u64) << i;
        }
        let mut motor = 0i32;
        for _ in 0..g.ticks {
            let (mut np, mut nm) = (0u64, 0u64);
            for i in 0..h {
                // a wire is +1 or -1, never both, so each count is of separate wires
                let (p, m) = (rec_plus[i], rec_minus[i]);
                let rec = (((p & zp) | (m & zm)).count_ones() as i32 - ((p & zm) | (m & zp)).count_ones() as i32) as f64;
                let input = if g.predator {
                    drive[i] + S_REC * rec // life.ts's order: (sense sum + bias) + neuron sum
                } else {
                    drive[i] + S_REC * rec + bias[i] // worm.ts's order: sense sum + neuron sum + bias
                };
                v[i] = leak[i] * v[i] + gain[i] * input;
                let up = v[i] > thr[i];
                np |= (up as u64) << i;
                nm |= ((!up && v[i] < -thr[i]) as u64) << i;
            }
            zp = np;
            zm = nm;
            motor += ((zp >> self.motor) & 1) as i32 - ((zm >> self.motor) & 1) as i32;
        }
        self.v[..h].copy_from_slice(&v[..h]);
        for i in 0..h {
            self.z[i] = ((zp >> i) & 1) as f64 - ((zm >> i) & 1) as f64;
        }
        motor
    }

    /// The same for a brain of more than 64 neurons: the same sums in the same order, the output bits in several
    /// words, the neurons taken 64 at a time (one word of output bits), each 64 in this function's own small lists.
    fn ticks_large(&mut self, x: &[f64]) -> i32 {
        let (h, inter, words) = (self.h, self.inter, self.words);
        let g = &self.g;
        let block = |b: usize| (b * 64, (h - b * 64).min(64)); // word b's neurons: the first one, and how many
        let live = self.live > 0;
        if live {
            // the extra input line: what each inter neuron's plastic synapses add or remove
            let extra = &mut self.extra[..inter];
            extra.fill(0.0);
            for (col, &xv) in self.dwt.chunks_exact(inter).zip(x) {
                if xv != 0.0 {
                    for (sum, w) in extra.iter_mut().zip(col) {
                        *sum += w * xv;
                    }
                }
            }
        }
        let (mut zp, mut zm, mut np, mut nm) = ([0u64; MOST_NEURONS / 64], [0u64; MOST_NEURONS / 64], [0u64; MOST_NEURONS / 64], [0u64; MOST_NEURONS / 64]);
        let mut sum = [0.0f64; 64];
        for b in 0..words {
            let (lo, n) = block(b);
            let readers = self.readers.saturating_sub(lo).min(n); // the neurons of this word that read a sense
            sum[..n].fill(0.0);
            if readers > 0 {
                for (col, &xv) in self.wt.chunks_exact(h).zip(x) {
                    if xv != 0.0 {
                        for (sum, w) in sum[..readers].iter_mut().zip(&col[lo..lo + readers]) {
                            *sum += w * xv;
                        }
                    }
                }
            }
            if live {
                for i in lo..inter.min(lo + n) {
                    sum[i - lo] += self.extra[i];
                }
            }
            let (mut wp, mut wm) = (0u64, 0u64);
            for i in 0..n {
                self.drive[lo + i] = if g.predator { S_IN * sum[i] + g.bias[lo + i] } else { S_IN * sum[i] }; // what does not change from tick to tick
                wp |= ((self.z[lo + i] > 0.0) as u64) << i;
                wm |= ((self.z[lo + i] < 0.0) as u64) << i;
            }
            zp[b] = wp;
            zm[b] = wm;
        }
        let (motor_word, motor_bit) = (self.motor / 64, self.motor % 64);
        let (mut v, mut count, mut motor) = ([0.0f64; 64], [0i32; 64], 0i32);
        for _ in 0..g.ticks {
            for b in 0..words {
                let (lo, n) = block(b);
                v[..n].copy_from_slice(&self.v[lo..lo + n]);
                let (thr, leak, bias, gain, drive) = (&g.thr[lo..lo + n], &g.leak[lo..lo + n], &g.bias[lo..lo + n], &self.gain[lo..lo + n], &self.drive[lo..lo + n]);
                // the neuron-to-neuron sums, a word of source neurons at a time. Only the neurons from wired.0 up to
                // wired.1 read any neuron (the worm's inter neurons read none: their sum is 0)
                count[..n].fill(0);
                let (from, to) = (self.wired.0.max(lo), self.wired.1.min(lo + n));
                if from < to {
                    for w in 0..words {
                        let (sp, sm) = (zp[w], zm[w]);
                        if sp | sm == 0 {
                            continue; // no neuron of this word fired: it adds 0 to every sum
                        }
                        let (plus, minus) = (&self.rec_plus[w * h + from..w * h + to], &self.rec_minus[w * h + from..w * h + to]);
                        for ((c, p), m) in count[from - lo..to - lo].iter_mut().zip(plus).zip(minus) {
                            // a wire is +1 or -1, never both, so each count is of separate wires
                            *c += ((p & sp) | (m & sm)).count_ones() as i32 - ((p & sm) | (m & sp)).count_ones() as i32;
                        }
                    }
                }
                if g.predator {
                    for i in 0..n {
                        v[i] = leak[i] * v[i] + gain[i] * (drive[i] + S_REC * count[i] as f64);
                    }
                } else {
                    for i in 0..n {
                        v[i] = leak[i] * v[i] + gain[i] * (drive[i] + S_REC * count[i] as f64 + bias[i]);
                    }
                }
                let (mut wp, mut wm) = (0u64, 0u64);
                for i in 0..n {
                    let up = v[i] > thr[i];
                    wp |= (up as u64) << i;
                    wm |= ((!up && v[i] < -thr[i]) as u64) << i;
                }
                self.v[lo..lo + n].copy_from_slice(&v[..n]);
                np[b] = wp;
                nm[b] = wm;
            }
            zp = np;
            zm = nm;
            motor += ((zp[motor_word] >> motor_bit) & 1) as i32 - ((zm[motor_word] >> motor_bit) & 1) as i32;
        }
        for i in 0..h {
            self.z[i] = ((zp[i / 64] >> (i % 64)) & 1) as f64 - ((zm[i / 64] >> (i % 64)) & 1) as f64;
        }
        motor
    }

    /// a sense-to-inter weight now: -1 / 0 / +1
    pub fn weight(&self, inter: usize, sense: usize) -> i8 {
        self.g.win[inter * self.e + sense] + self.dwt[sense * self.inter + inter] as i8
    }
    /// how many plastic synapses hold a different weight from the one the snake was born with
    pub fn changed(&self) -> u32 {
        self.live as u32
    }
    /// the learned amounts added up, and their sizes added up (the checksums in life.json)
    pub fn learned(&self) -> (f64, f64) {
        (self.acc.iter().sum(), self.acc.iter().map(|a| a.abs()).sum())
    }
}
