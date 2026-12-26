//! What the app sees. Three objects: `Brain` (one brain's numbers), `Evolution` (a run) and `Life` (one game played
//! by one brain, a move at a time, with everything a picture of the game and of the firing neurons needs).
//!
//! `game` is 0 for the predator world (17 senses), 1 for the first Snake (7 senses) and 2 for the memory world
//! (20 senses: the predator world plus a 4-slot memory in the snake's body) and 3 for the needs world (23 senses:
//! two reserves, energy and water, a pond, five things and a 5-slot memory) and 4 for the prediction world (20
//! senses: the predator world plus a critic's prediction and the two signs of its surprise), everywhere.
//! Cells are row * 64 + column. Lists come back as typed arrays (a fresh copy each call).

use crate::evolve::{self, Settings};
use crate::game::{Deal, World, EV_DIED, S};
use crate::needs::NeedsDeal;
use crate::net::{Arm, Genome, Net, Prediction, Shape, Structure, H, WORLD_SENSES};
use wasm_bindgen::prelude::*;

/// the predator world
pub const GAME_PREDATOR: u32 = 0;
/// the first Snake
pub const GAME_SNAKE: u32 = 1;
/// the memory world: the predator world with a one-shot memory (labs/games-worm/ep04_snake_memory/memory.py)
pub const GAME_MEMORY: u32 = 2;
/// the needs world: energy and water, a pond, five things (labs/games-worm/ep05_snake_needs/needs.py)
pub const GAME_NEEDS: u32 = 3;
/// the prediction world: the predator world with a critic that predicts, is surprised and teaches
/// (labs/games-worm/ep07_prediction/prediction.py)
pub const GAME_PREDICTION: u32 = 4;

fn fail(message: String) -> JsError {
    JsError::new(&message)
}
/// a shape from the numbers JavaScript passes; structure: 0 worm, 1 deep, 2 dense, 3 modular
fn shape_of(inter: u32, command: u32, structure: u32, middle: u32, loops: u32) -> Result<Shape, JsError> {
    let structure = Structure::from_number(structure).ok_or_else(|| fail("structure is 0 worm, 1 deep, 2 dense or 3 modular".into()))?;
    let shape = Shape::new(inter as usize, command as usize, structure, middle as usize, loops as usize);
    shape.check().map_err(fail)?;
    Ok(shape)
}

/// One brain: 19 neurons, wires of -1 / 0 / +1, a threshold, a bias and a leak per neuron, and (predator and memory
/// worlds) which sense-to-inter synapses may learn during life, how fast, and how long a synapse stays "busy".
/// A memory-world brain also says whether its body's memory is on.
#[wasm_bindgen]
#[derive(Clone)]
pub struct Brain {
    pub(crate) g: Genome,
}

impl Brain {
    #[allow(clippy::too_many_arguments)]
    fn build(game: u32, memory: bool, shape: Shape, win: &[i8], wrec: &[i8], thr: &[f64], bias: &[f64], leak: &[f64], plastic: &[u8], rate: f64, fade: f64, ticks: u32) -> Result<Brain, JsError> {
        let (memory_world, needs) = (game == GAME_MEMORY, game == GAME_NEEDS);
        let predator = game == GAME_PREDATOR || memory_world || needs;
        let mut g = Genome {
            predator, memory_world, needs, memory: memory && (memory_world || needs), shape, win: win.to_vec(), wrec: wrec.to_vec(), thr: thr.to_vec(), bias: bias.to_vec(),
            leak: leak.to_vec(), plastic: plastic.to_vec(), rate, fade, ticks, prediction: None,
        };
        if plastic.is_empty() {
            g.plastic = vec![0; shape.inter * g.senses()];
        }
        g.check().map_err(fail)?;
        Ok(Brain { g })
    }
}

#[wasm_bindgen]
impl Brain {
    /// A brain from its numbers, e.g. one from life.json. win: 19 x senses, row by row; wrec: 19 x 19;
    /// thr, bias, leak: 19 each; plastic: 12 x senses of 0 / 1 (empty = none); rate 0 = a fixed brain.
    /// game 2 (the memory world) gives a brain whose memory is ON; `Brain.memory_world` makes either kind.
    /// game 3 (the needs world, 23 senses) likewise; `Brain.needs_world` makes either kind.
    #[wasm_bindgen(constructor)]
    pub fn new(game: u32, win: &[i8], wrec: &[i8], thr: &[f64], bias: &[f64], leak: &[f64], plastic: &[u8], rate: f64, fade: f64, ticks: u32) -> Result<Brain, JsError> {
        Brain::build(game, game == GAME_MEMORY || game == GAME_NEEDS, Shape::WORM, win, wrec, thr, bias, leak, plastic, rate, fade, ticks)
    }
    /// A memory-world brain (20 senses) from its numbers, as `new`. memory: true = the body's memory is written to
    /// (memory.py's "memory" brains); false = the control, whose three recall senses stay 0 (its "fixed" brains).
    pub fn memory_world(win: &[i8], wrec: &[i8], thr: &[f64], bias: &[f64], leak: &[f64], plastic: &[u8], rate: f64, fade: f64, ticks: u32, memory: bool) -> Result<Brain, JsError> {
        Brain::build(GAME_MEMORY, memory, Shape::WORM, win, wrec, thr, bias, leak, plastic, rate, fade, ticks)
    }
    /// A needs-world brain (23 senses, synapses fixed) from its numbers: win 19 x 23, wrec 19 x 19, thr, bias, leak
    /// 19 each. memory: true = the body's 5-slot memory is written to (needs.py's "memory" brains); false = the
    /// control, whose three recall senses stay 0 (its "fixed" brains).
    pub fn needs_world(win: &[i8], wrec: &[i8], thr: &[f64], bias: &[f64], leak: &[f64], ticks: u32, memory: bool) -> Result<Brain, JsError> {
        Brain::build(GAME_NEEDS, memory, Shape::WORM, win, wrec, thr, bias, leak, &[], 0.0, 0.0, ticks)
    }
    /// A prediction-world brain (20 senses: the predator world's 17, then the critic's prediction and the two signs
    /// of its surprise) from its numbers: win 19 x 20, wrec 19 x 19, thr, bias, leak 19 each, plastic 12 x 20
    /// (empty = none). arm: 0 fixed (nothing learns), 1 critic (the prediction is learned and sensed), 2 critic +
    /// actor (surprise also teaches the plastic synapses), 3 raw reward (the predator world's plasticity, no critic).
    /// rate: the synapses' learning rate (arms 2 and 3); critic_rate, gamma: the critic's (arms 1 and 2).
    #[allow(clippy::too_many_arguments)]
    pub fn prediction_world(arm: u32, win: &[i8], wrec: &[i8], thr: &[f64], bias: &[f64], leak: &[f64], plastic: &[u8], rate: f64, fade: f64, critic_rate: f64, gamma: f64, ticks: u32) -> Result<Brain, JsError> {
        let arm = Arm::from_number(arm).ok_or_else(|| fail("arm is 0 fixed, 1 critic, 2 critic + actor or 3 raw reward".into()))?;
        let mut g = Genome {
            predator: true, memory_world: false, needs: false, memory: false, shape: Shape::WORM, win: win.to_vec(), wrec: wrec.to_vec(), thr: thr.to_vec(), bias: bias.to_vec(),
            leak: leak.to_vec(), plastic: plastic.to_vec(), rate: if arm.actor() { rate } else { 0.0 }, fade, ticks,
            prediction: Some(Prediction { arm, critic_rate: if arm.critic() { critic_rate } else { 0.0 }, gamma: if arm.critic() { gamma } else { 0.0 } }),
        };
        if plastic.is_empty() {
            g.plastic = vec![0; g.shape.inter * g.senses()];
        }
        g.check().map_err(fail)?;
        Ok(Brain { g })
    }
    /// prediction world: the brain's arm, 0 fixed, 1 critic, 2 critic + actor, 3 raw reward (every other game: 0)
    #[wasm_bindgen(getter)]
    pub fn arm(&self) -> u32 {
        self.g.prediction.map_or(0, |p| p.arm.number())
    }
    /// prediction world: how fast the critic's weights move (0 where there is no critic)
    #[wasm_bindgen(getter)]
    pub fn critic_rate(&self) -> f64 {
        self.g.prediction.map_or(0.0, |p| p.critic_rate)
    }
    /// prediction world: how much less a later gain or loss counts in the prediction (0 where there is no critic)
    #[wasm_bindgen(getter)]
    pub fn gamma(&self) -> f64 {
        self.g.prediction.map_or(0.0, |p| p.gamma)
    }
    /// A brain of any size and structure, from its numbers. inter, command: how many of each (there is always 1 motor
    /// neuron, the last one); structure: 0 worm, 1 deep (a middle layer of `middle` neurons between inter and command;
    /// 0 = as many as command), 2 dense (every neuron may read every sense and every neuron), 3 modular (the command
    /// layer cut into `loops` separate loops). With n = inter + middle + command + 1 neurons, numbered in that order:
    /// win n x senses, wrec n x n, thr, bias, leak n each, plastic inter x senses (empty = none). memory: memory and
    /// needs worlds, is the body's memory written to. A wire outside the structure is refused.
    /// `Brain.shaped(game, true, 12, 6, 0, 0, 0, ...)` is the same brain as `new Brain(game, ...)`.
    #[allow(clippy::too_many_arguments)]
    pub fn shaped(game: u32, memory: bool, inter: u32, command: u32, structure: u32, middle: u32, loops: u32, win: &[i8], wrec: &[i8], thr: &[f64], bias: &[f64], leak: &[f64], plastic: &[u8], rate: f64, fade: f64, ticks: u32) -> Result<Brain, JsError> {
        let brain = Brain::build(game, memory, shape_of(inter, command, structure, middle, loops)?, win, wrec, thr, bias, leak, plastic, rate, fade, ticks)?;
        if let Some((to, from, sense)) = brain.g.stray_wire() {
            return Err(fail(format!("neuron {to} may not read {} {from} in a {} brain", if sense { "sense" } else { "neuron" }, brain.g.shape.structure.name())));
        }
        Ok(brain)
    }
    /// neurons in this brain: inter + middle + command + 1 motor (19 for the worm brain every game started with)
    #[wasm_bindgen(getter)]
    pub fn neurons(&self) -> u32 {
        self.g.shape.h() as u32
    }
    /// inter neurons: neurons 0 .. inter
    #[wasm_bindgen(getter)]
    pub fn inter(&self) -> u32 {
        self.g.shape.inter as u32
    }
    /// middle-layer neurons, after the inter neurons (deep brains only; otherwise 0)
    #[wasm_bindgen(getter)]
    pub fn middle(&self) -> u32 {
        self.g.shape.middle as u32
    }
    /// command neurons, after the inter and middle neurons; the motor neuron is the last neuron
    #[wasm_bindgen(getter)]
    pub fn command(&self) -> u32 {
        self.g.shape.command as u32
    }
    /// separate loops in the command layer (modular brains; otherwise 1)
    #[wasm_bindgen(getter)]
    pub fn loops(&self) -> u32 {
        self.g.shape.loops as u32
    }
    /// 0 worm, 1 deep, 2 dense, 3 modular
    #[wasm_bindgen(getter)]
    pub fn structure(&self) -> u32 {
        self.g.shape.structure.number()
    }
    /// does this brain's structure allow neuron `to` to read neuron `from`
    pub fn may_read(&self, to: u32, from: u32) -> bool {
        let h = self.g.shape.h() as u32;
        to < h && from < h && self.g.shape.reads(to as usize, from as usize)
    }
    /// does this brain's structure allow neuron `neuron` to read the senses
    pub fn may_sense(&self, neuron: u32) -> bool {
        (neuron as usize) < self.g.shape.h() && self.g.shape.reads_sense(neuron as usize)
    }
    /// how many wires the structure allows in all: the size of evolution's search
    #[wasm_bindgen(getter)]
    pub fn wires_allowed(&self) -> u32 {
        evolve::wires(&self.g.shape, self.g.senses()) as u32
    }
    /// this brain with its body's memory switched on or off (memory and needs worlds; other brains come back unchanged)
    pub fn with_memory(&self, memory: bool) -> Brain {
        let mut g = self.g.clone();
        g.memory = memory && (g.memory_world || g.needs);
        Brain { g }
    }
    /// 0 predator world, 1 first Snake, 2 memory world, 3 needs world, 4 prediction world
    #[wasm_bindgen(getter)]
    pub fn game(&self) -> u32 {
        if self.g.prediction.is_some() {
            GAME_PREDICTION
        } else if self.g.needs {
            GAME_NEEDS
        } else if self.g.memory_world {
            GAME_MEMORY
        } else if self.g.predator {
            GAME_PREDATOR
        } else {
            GAME_SNAKE
        }
    }
    /// memory world: is the body's memory written to (always false in the other games)
    #[wasm_bindgen(getter)]
    pub fn memory(&self) -> bool {
        self.g.memory
    }
    /// how many senses this brain reads: 17, 7, 20 or 23
    #[wasm_bindgen(getter)]
    pub fn senses(&self) -> u32 {
        self.g.senses() as u32
    }
    /// sense-to-neuron wires, 19 x senses, row by row
    #[wasm_bindgen(getter)]
    pub fn win(&self) -> Vec<i8> {
        self.g.win.clone()
    }
    /// neuron-to-neuron wires, 19 x 19: wrec[to * 19 + from]
    #[wasm_bindgen(getter)]
    pub fn wrec(&self) -> Vec<i8> {
        self.g.wrec.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn thr(&self) -> Vec<f64> {
        self.g.thr.clone()
    }
    #[wasm_bindgen(getter)]
    pub fn bias(&self) -> Vec<f64> {
        self.g.bias.clone()
    }
    /// exp(-1 / time constant in ticks), per neuron
    #[wasm_bindgen(getter)]
    pub fn leak(&self) -> Vec<f64> {
        self.g.leak.clone()
    }
    /// 12 x senses of 0 / 1: which sense-to-inter synapses may learn
    #[wasm_bindgen(getter)]
    pub fn plastic(&self) -> Vec<u8> {
        self.g.plastic.clone()
    }
    /// learning rate; 0 = fixed
    #[wasm_bindgen(getter)]
    pub fn rate(&self) -> f64 {
        self.g.rate
    }
    #[wasm_bindgen(getter)]
    pub fn fade(&self) -> f64 {
        self.g.fade
    }
    /// neuron ticks per game move
    #[wasm_bindgen(getter)]
    pub fn ticks(&self) -> u32 {
        self.g.ticks
    }
}

/// One evolution run. Deterministic for a seed (its own random numbers, not torch's).
#[wasm_bindgen]
pub struct Evolution {
    e: evolve::Evolution,
}

impl Evolution {
    #[allow(clippy::too_many_arguments)]
    fn build(game: u32, memory: bool, shape: Shape, population: u32, kept: u32, games: u32, move_cap: u32, seed: u32, plastic: bool, capacitor: bool) -> Evolution {
        Evolution {
            e: evolve::Evolution::new(Settings {
                predator: game == GAME_PREDATOR || game == GAME_MEMORY || game == GAME_NEEDS, population: population as usize, kept: kept as usize,
                games: games as usize, move_cap, seed, plastic, capacitor, memory_world: game == GAME_MEMORY, memory, needs: game == GAME_NEEDS, shape, needs_ease: false,
                prediction: None,
            }),
        }
    }
}

#[wasm_bindgen]
impl Evolution {
    /// population: snakes per generation; kept: the best that are kept and bred from; games: games each snake plays
    /// per generation; move_cap: longest game; plastic: synapses may learn during life (not in the first Snake);
    /// capacitor: each neuron's leak is evolved (false = "instant", no neuron holds charge).
    /// Python's runs: predator world 128, 16, 8, 1500; first Snake 128, 16, 8, 2000.
    /// game 2 (the memory world) evolves brains whose memory is ON; `Evolution.memory_world` evolves either kind.
    /// game 3 (the needs world) likewise; `Evolution.needs_world` evolves either kind.
    #[wasm_bindgen(constructor)]
    pub fn new(game: u32, population: u32, kept: u32, games: u32, move_cap: u32, seed: u32, plastic: bool, capacitor: bool) -> Evolution {
        Evolution::build(game, game == GAME_MEMORY || game == GAME_NEEDS, Shape::WORM, population, kept, games, move_cap, seed, plastic, capacitor)
    }
    /// A run in the memory world. memory: true = the body's memory is written to; false = the control, whose three
    /// recall senses stay 0. The other settings as `new` (memory.py's run: 128, 16, 8, 1500, synapses fixed).
    pub fn memory_world(population: u32, kept: u32, games: u32, move_cap: u32, seed: u32, memory: bool, plastic: bool, capacitor: bool) -> Evolution {
        Evolution::build(GAME_MEMORY, memory, Shape::WORM, population, kept, games, move_cap, seed, plastic, capacitor)
    }
    /// A run in the needs world, synapses fixed. memory: true = the body's memory is written to; false = the
    /// control, whose three recall senses stay 0 (needs.py's run: 128, 16, 8, 1500).
    pub fn needs_world(population: u32, kept: u32, games: u32, move_cap: u32, seed: u32, memory: bool, capacitor: bool) -> Evolution {
        Evolution::build(GAME_NEEDS, memory, Shape::WORM, population, kept, games, move_cap, seed, false, capacitor)
    }
    /// A run in the prediction world, no-leak neurons. arm: 0 fixed, 1 critic, 2 critic + actor, 3 raw reward (see
    /// `Brain.prediction_world`). The other settings as `new` (prediction.py's run: 128, 16, 8, 1500).
    pub fn prediction_world(arm: u32, population: u32, kept: u32, games: u32, move_cap: u32, seed: u32) -> Result<Evolution, JsError> {
        let arm = Arm::from_number(arm).ok_or_else(|| fail("arm is 0 fixed, 1 critic, 2 critic + actor or 3 raw reward".into()))?;
        Ok(Evolution { e: evolve::Evolution::new(Settings { population: population as usize, kept: kept as usize, games: games as usize, move_cap, ..Settings::prediction(seed, arm) }) })
    }
    /// A run of brains of any size and structure, in any game. inter, command, structure, middle, loops: as
    /// `Brain.shaped` (structure 0 worm, 1 deep, 2 dense, 3 modular). memory: memory and needs worlds, is the body's
    /// memory written to. The other settings as `new`.
    /// `Evolution.shaped(game, true, 12, 6, 0, 0, 0, ...)` is the same run as `new Evolution(game, ...)`.
    #[allow(clippy::too_many_arguments)]
    pub fn shaped(game: u32, memory: bool, inter: u32, command: u32, structure: u32, middle: u32, loops: u32, population: u32, kept: u32, games: u32, move_cap: u32, seed: u32, plastic: bool, capacitor: bool) -> Result<Evolution, JsError> {
        Ok(Evolution::build(game, memory, shape_of(inter, command, structure, middle, loops)?, population, kept, games, move_cap, seed, plastic, capacitor))
    }
    /// neurons in each brain of this run
    #[wasm_bindgen(getter)]
    pub fn neurons(&self) -> u32 {
        self.e.s.shape.h() as u32
    }
    /// how many wires evolution may set in each brain: the size of its search
    #[wasm_bindgen(getter)]
    pub fn wires_allowed(&self) -> u32 {
        evolve::wires(&self.e.s.shape, self.e.best().senses()) as u32
    }
    /// 0 predator world, 1 first Snake, 2 memory world, 3 needs world, 4 prediction world
    #[wasm_bindgen(getter)]
    pub fn game(&self) -> u32 {
        if self.e.s.prediction.is_some() {
            GAME_PREDICTION
        } else if self.e.s.needs {
            GAME_NEEDS
        } else if self.e.s.memory_world {
            GAME_MEMORY
        } else if self.e.s.predator {
            GAME_PREDATOR
        } else {
            GAME_SNAKE
        }
    }
    /// memory and needs worlds: do the snakes of this run have their memory on
    #[wasm_bindgen(getter)]
    pub fn memory(&self) -> bool {
        self.e.s.memory
    }
    /// Play one generation and breed the next. -> [best, average, best yet]: the best snake's mean moves lived
    /// (first Snake: mean food eaten), the population's mean, and the highest best of any generation so far.
    pub fn step_generation(&mut self) -> Vec<f64> {
        let r = self.e.step();
        vec![r.best, r.average, r.best_yet]
    }
    /// generations played so far
    #[wasm_bindgen(getter)]
    pub fn generation(&self) -> u32 {
        self.e.generation
    }
    /// game moves played in the last generation, all snakes and games together
    #[wasm_bindgen(getter)]
    pub fn moves_played(&self) -> f64 {
        self.e.last.moves as f64
    }
    /// the best snake of the generation just played
    pub fn best_brain(&self) -> Brain {
        Brain { g: self.e.best() }
    }
    /// The champion: of the kept snakes, the best on `games` fresh games of at most `move_cap` moves, dealt from
    /// `seed` (Python: 64 games; 3,000 moves in the predator world, 6,000 in the first Snake).
    pub fn champion(&self, games: u32, move_cap: u32, seed: u32) -> Brain {
        Brain { g: self.e.champion(games as usize, move_cap, seed) }
    }
    /// The seed of training game `k` of generation `generation` (0 = the first): `new Life(brain, seed)` is that game.
    pub fn game_seed(&self, generation: u32, k: u32) -> u32 {
        evolve::game_seed(self.e.s.seed, generation, k)
    }
}

/// One game played by one brain, a move at a time.
#[wasm_bindgen]
pub struct Life {
    net: Net,
    world: World,
    colours: Vec<u8>,
    fed: Vec<f64>,
    turn: i32,
    event: u32,
}

impl Life {
    fn start(brain: &Brain, deal: Deal) -> Life {
        Life::begin(brain, brain.g.world(&deal), deal.colour.to_vec())
    }
    fn start_needs(brain: &Brain, deal: NeedsDeal) -> Life {
        Life::begin(brain, brain.g.needs_world(&deal), deal.colour.to_vec())
    }
    fn begin(brain: &Brain, world: World, colours: Vec<u8>) -> Life {
        let mut fed = vec![0.0; brain.g.senses()];
        world.senses(&mut fed);
        Life { net: Net::new(brain.g.clone()), world, colours, fed, turn: 0, event: 0 }
    }
}

#[wasm_bindgen]
impl Life {
    /// a new life of `brain` in the game dealt from `game_seed` (the engine's own deal, not a torch one)
    #[wasm_bindgen(constructor)]
    pub fn new(brain: &Brain, game_seed: u32) -> Life {
        if brain.g.needs {
            return Life::start_needs(brain, NeedsDeal::random(game_seed));
        }
        Life::start(brain, Deal::random(game_seed))
    }
    /// A life in a given needs-world game, e.g. a recording's (the brain must be a needs-world brain). seq: the
    /// cells food and poison appear on; bseq: the bonus cells; colour: 5 different numbers 0-4 for food / bonus /
    /// poison / predator / pond; hunter: the predator's first cell; pond: the pond's cell.
    pub fn needs_from_deal(brain: &Brain, seq: &[u16], bseq: &[u16], start_dir: u32, colour: &[u8], hunter: u32, pond: u32) -> Result<Life, JsError> {
        let cell = |c: u32| c < (S * S) as u32;
        if !brain.g.needs {
            return Err(fail("not a needs-world brain".into()));
        }
        if seq.is_empty() || bseq.is_empty() || !seq.iter().chain(bseq).all(|&c| cell(c as u32)) || !cell(hunter) || !cell(pond) || start_dir > 3 {
            return Err(fail("a cell is outside the 64 x 64 grid, a list of cells is empty, or the heading is not 0-3".into()));
        }
        let mut sorted = colour.to_vec();
        sorted.sort_unstable();
        if sorted != [0, 1, 2, 3, 4] {
            return Err(fail("the needs world needs 5 different colours of 0-4".into()));
        }
        let colour = core::array::from_fn(|i| colour[i]);
        Ok(Life::start_needs(brain, NeedsDeal { seq: seq.to_vec(), bseq: bseq.to_vec(), dir: start_dir as u8, colour, hunter: hunter as u16, pond: pond as u16 }))
    }
    /// A life in a given game, e.g. a recording's. seq: the cells food and poison appear on (first Snake: its food
    /// cells); bseq: the bonus cells; colour: 4 numbers 0-3 for food / bonus / poison / predator; hunter: the
    /// predator's first cell. The first Snake uses only seq and start_dir (pass empty lists and 0 for the rest).
    pub fn from_deal(brain: &Brain, seq: &[u16], bseq: &[u16], start_dir: u32, colour: &[u8], hunter: u32) -> Result<Life, JsError> {
        let cell = |c: u32| c < (S * S) as u32;
        if brain.g.needs {
            return Err(fail("a needs-world brain plays a needs-world game: use needs_from_deal".into()));
        }
        if seq.is_empty() || !seq.iter().all(|&c| cell(c as u32)) || !bseq.iter().all(|&c| cell(c as u32)) || !cell(hunter) || start_dir > 3 {
            return Err(fail("a cell is outside the 64 x 64 grid, the list of cells is empty, or the heading is not 0-3".into()));
        }
        let mut deal = Deal { seq: seq.to_vec(), bseq: bseq.to_vec(), dir: start_dir as u8, colour: [0; 4], hunter: hunter as u16 };
        if brain.g.predator {
            if bseq.is_empty() || colour.len() != 4 || colour.iter().any(|&c| c > 3) {
                return Err(fail("the predator world needs bonus cells and 4 colours of 0-3".into()));
            }
            deal.colour.copy_from_slice(colour);
        }
        Ok(Life::start(brain, deal))
    }

    /// One game move: the brain reads the senses, ticks, turns the snake, and learns. -> is the snake still alive.
    pub fn step(&mut self) -> bool {
        if !self.world.alive() {
            self.event = 0;
            return false;
        }
        self.world.senses(&mut self.fed);
        self.turn = self.net.step(&self.fed, self.world.felt());
        if self.net.g.prediction.is_some() {
            self.fed[WORLD_SENSES..].copy_from_slice(&self.net.sensed()); // what the brain read as senses 17-19
        }
        self.event = self.world.step(self.turn);
        self.world.alive()
    }

    /// Prediction world: the critic's prediction p on the last move, before it is kept to -1 .. +1 for sense 17
    /// (0 where there is no critic, and in every other game).
    #[wasm_bindgen(getter)]
    pub fn prediction(&self) -> f64 {
        self.net.p
    }
    /// Prediction world: the surprise delta on the last move: above 0 = better than predicted, below 0 = worse
    /// (0 where there is no critic, and in every other game). Senses 18 and 19 are its two signs, kept to 0 .. 1.
    #[wasm_bindgen(getter)]
    pub fn surprise(&self) -> f64 {
        self.net.delta
    }
    /// Prediction world: r on the last move, what the move before it gave or took / 50 (every other game: 0).
    #[wasm_bindgen(getter)]
    pub fn reward(&self) -> f64 {
        self.net.r
    }
    /// Prediction world: the critic's weights now, one per world sense (17; all 0 where there is no critic). Every
    /// other game: empty.
    pub fn critic_weights(&self) -> Vec<f64> {
        if self.net.g.prediction.is_some() { self.net.w.clone() } else { vec![] }
    }
    /// Prediction world, the ablation: from move `at` of this life on, nothing is learned (the critic's weights and
    /// the synapses stay as they are; the prediction and the surprise are still worked out and sensed). 0 = learning
    /// is off for the whole life. Has no effect in the other games.
    pub fn stop_learning_at(&mut self, at: u32) {
        self.net.learn_until = at;
    }

    /// One game move steered from outside (-1 left, 0 straight on, +1 right): the brain is not asked and does
    /// not learn. For a game played by hand or by a rule. -> is the snake still alive.
    pub fn steer(&mut self, turn: i32) -> bool {
        if !self.world.alive() {
            self.event = 0;
            return false;
        }
        self.world.senses(&mut self.fed);
        self.turn = turn.signum();
        self.event = self.world.step(self.turn);
        self.world.alive()
    }

    #[wasm_bindgen(getter)]
    pub fn alive(&self) -> bool {
        self.world.alive()
    }
    /// moves played
    #[wasm_bindgen(getter)]
    pub fn moves(&self) -> u32 {
        match &self.world {
            World::Predator(g) => g.t as u32,
            World::Snake(g) => g.t as u32,
            World::Needs(g) => g.t as u32,
        }
    }
    /// predator, memory and needs worlds: moves the snake was still alive after. First Snake: moves it made.
    #[wasm_bindgen(getter)]
    pub fn life(&self) -> u32 {
        match &self.world {
            World::Predator(g) => g.life as u32,
            World::Snake(g) => g.moves as u32,
            World::Needs(g) => g.life as u32,
        }
    }
    /// What the last move did, as bits added together: 1 ate food, 2 ate the bonus, 4 ate poison, 8 bitten by the
    /// predator, 16 bumped into a wall or its body, 32 died on this move, 64 drank at the pond (needs world). 0 = nothing.
    #[wasm_bindgen(getter)]
    pub fn event(&self) -> u32 {
        self.event
    }
    /// the last move's turn: -1 left, 0 straight on, +1 right
    #[wasm_bindgen(getter)]
    pub fn turn(&self) -> i32 {
        self.turn
    }
    /// the head's cell
    #[wasm_bindgen(getter)]
    pub fn head(&self) -> u32 {
        (match &self.world {
            World::Predator(g) => g.head(),
            World::Snake(g) => g.head(),
            World::Needs(g) => g.head(),
        }) as u32
    }
    /// the heading: 0 up, 1 right, 2 down, 3 left
    #[wasm_bindgen(getter)]
    pub fn heading(&self) -> u32 {
        (match &self.world {
            World::Predator(g) => g.dir,
            World::Snake(g) => g.dir,
            World::Needs(g) => g.dir,
        }) as u32
    }
    /// the snake's cells, head first
    pub fn body(&self) -> Vec<i32> {
        match &self.world {
            World::Predator(g) => g.body(),
            World::Snake(g) => g.body(),
            World::Needs(g) => g.body(),
        }
    }
    /// how long the snake is (it may cover fewer cells while it is still growing out)
    #[wasm_bindgen(getter)]
    pub fn length(&self) -> u32 {
        (match &self.world {
            World::Predator(g) => g.length,
            World::Snake(g) => g.length,
            World::Needs(g) => g.length,
        }) as u32
    }
    /// the cells of food / bonus / poison / predator; -1 = not on the grid now (the first Snake has only food).
    /// The needs world lists 5: the pond is the last.
    pub fn things(&self) -> Vec<i32> {
        match &self.world {
            World::Predator(g) => {
                let (cells, there) = g.items();
                (0..4).map(|i| if there[i] { cells[i] } else { -1 }).collect()
            }
            World::Snake(g) => vec![g.food, -1, -1, -1],
            World::Needs(g) => {
                let (cells, there) = g.items();
                (0..5).map(|i| if there[i] { cells[i] } else { -1 }).collect()
            }
        }
    }
    /// the colour dealt to food / bonus / poison / predator in this game: 0 red, 1 blue, 2 purple, 3 yellow.
    /// The tone is the same number: 0 low, 1 middle, 2 high, 3 top. (The first Snake deals none: all 0.)
    /// The needs world deals 5, the pond last, and a fifth colour and tone: 4 cyan.
    pub fn colours(&self) -> Vec<u8> {
        self.colours.clone()
    }
    /// is the predator resting after a bite
    #[wasm_bindgen(getter)]
    pub fn predator_resting(&self) -> bool {
        match &self.world {
            World::Predator(g) => g.rest > 0,
            World::Needs(g) => g.rest > 0,
            World::Snake(_) => false,
        }
    }
    /// moves the snake still cannot move for, after poison
    #[wasm_bindgen(getter)]
    pub fn stuck(&self) -> u32 {
        match &self.world {
            World::Predator(g) => g.stuck as u32,
            World::Snake(_) => 0,
            World::Needs(g) => g.stuck as u32,
        }
    }
    /// What the snake remembers of each tone (0 low, 1 middle, 2 high, 3 top), -1 .. +1: the memory world's 4 slots.
    /// The slot of the thing whose colour is c is remembered()[c]. All 0 while the memory is off and in the predator
    /// world; the first Snake has none (empty). The needs world has 5 slots.
    pub fn remembered(&self) -> Vec<f64> {
        match &self.world {
            World::Predator(g) => g.memory.to_vec(),
            World::Needs(g) => g.memory.to_vec(),
            World::Snake(_) => vec![],
        }
    }
    /// The tone that is loudest now, both ears added: 0 low, 1 middle, 2 high, 3 top. In the memory world it is the
    /// slot the next move writes to if that move gives or takes 10 health or more. (The first Snake hears nothing: 0.)
    #[wasm_bindgen(getter)]
    pub fn loudest(&self) -> u32 {
        match &self.world {
            World::Predator(g) => g.loudest_now() as u32,
            World::Snake(_) => 0,
            World::Needs(g) => g.loudest_now() as u32,
        }
    }
    /// health now (the first Snake has none: NaN). The needs world has two reserves: this is the lower of them.
    #[wasm_bindgen(getter)]
    pub fn health(&self) -> f64 {
        match &self.world {
            World::Predator(g) => g.health,
            World::Snake(_) => f64::NAN,
            World::Needs(g) => g.energy.min(g.water),
        }
    }
    /// needs world: the energy reserve (predator and memory worlds: health; the first Snake: NaN)
    #[wasm_bindgen(getter)]
    pub fn energy(&self) -> f64 {
        match &self.world {
            World::Predator(g) => g.health,
            World::Snake(_) => f64::NAN,
            World::Needs(g) => g.energy,
        }
    }
    /// needs world: the water reserve (every other game: NaN)
    #[wasm_bindgen(getter)]
    pub fn water(&self) -> f64 {
        match &self.world {
            World::Needs(g) => g.water,
            _ => f64::NAN,
        }
    }
    /// needs world: how many times the snake has stepped onto the pond (every other game: 0)
    #[wasm_bindgen(getter)]
    pub fn drinks(&self) -> u32 {
        match &self.world {
            World::Needs(g) => g.count[3] as u32,
            _ => 0,
        }
    }
    /// food, bonus, poison eaten so far
    pub fn eaten(&self) -> Vec<u32> {
        match &self.world {
            World::Predator(g) => g.count.iter().map(|&n| n as u32).collect(),
            World::Snake(g) => vec![g.score as u32, 0, 0],
            World::Needs(g) => g.count[..3].iter().map(|&n| n as u32).collect(),
        }
    }
    /// bites and bumps in the first 500 moves, moves 500-1,500, and later: [bites, bumps] x 3, then the moves
    /// alive in each of the three (9 numbers; predator and memory worlds). The needs world: [bites, bumps] of the
    /// whole life. The first Snake: empty.
    pub fn hurts(&self) -> Vec<u32> {
        match &self.world {
            World::Predator(g) => g.hurt.iter().flatten().chain(&g.lived).map(|&n| n as u32).collect(),
            World::Snake(_) => vec![],
            World::Needs(g) => vec![g.bites as u32, g.bumps as u32],
        }
    }
    /// the senses the brain read on the last move (before the first move: the senses it is about to read)
    pub fn senses(&self) -> Vec<f64> {
        self.fed.clone()
    }
    /// the senses of the game as it is now, which the next move will read (prediction world: senses 17-19 are not
    /// worked out until that move, and read 0 here)
    pub fn senses_now(&self) -> Vec<f64> {
        let mut x = vec![0.0; self.fed.len()];
        self.world.senses(&mut x);
        x
    }
    /// every neuron's output after the last tick of the last move: -1 / 0 / +1 (the 19-neuron brain: 12 inter, 6
    /// command, 1 motor; a shaped brain: `brain.neurons` of them, inter, middle, command, motor)
    pub fn outputs(&self) -> Vec<f64> {
        self.net.z.clone()
    }
    /// every neuron's charge after the last tick
    pub fn charges(&self) -> Vec<f64> {
        self.net.v.clone()
    }
    /// the sense-to-inter weights as they are now, inter neurons (12 in the worm brain) x senses of -1 / 0 / +1 (a plastic brain's change in life)
    pub fn weights(&self) -> Vec<i8> {
        let e = self.fed.len();
        (0..self.net.g.shape.inter * e).map(|j| self.net.weight(j / e, j % e)).collect()
    }
    /// how many plastic synapses hold a different weight from the one the snake was born with
    #[wasm_bindgen(getter)]
    pub fn changed(&self) -> u32 {
        self.net.changed()
    }
    /// [the learned amounts added up, their sizes added up]: the checksums recorded in life.json
    pub fn learned(&self) -> Vec<f64> {
        let (sum, abs) = self.net.learned();
        vec![sum, abs]
    }
}

/// the event bit for "died on this move", for callers in Rust
pub const DIED: u32 = EV_DIED;
/// neurons in the worm brain every game started with (a shaped brain: `Brain::neurons`)
pub const NEURONS: usize = H;
