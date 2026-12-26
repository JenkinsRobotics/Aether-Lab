/* tslint:disable */
/* eslint-disable */

/**
 * One brain: 19 neurons, wires of -1 / 0 / +1, a threshold, a bias and a leak per neuron, and (predator and memory
 * worlds) which sense-to-inter synapses may learn during life, how fast, and how long a synapse stays "busy".
 * A memory-world brain also says whether its body's memory is on.
 */
export class Brain {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * does this brain's structure allow neuron `to` to read neuron `from`
     */
    may_read(to: number, from: number): boolean;
    /**
     * does this brain's structure allow neuron `neuron` to read the senses
     */
    may_sense(neuron: number): boolean;
    /**
     * A memory-world brain (20 senses) from its numbers, as `new`. memory: true = the body's memory is written to
     * (memory.py's "memory" brains); false = the control, whose three recall senses stay 0 (its "fixed" brains).
     */
    static memory_world(win: Int8Array, wrec: Int8Array, thr: Float64Array, bias: Float64Array, leak: Float64Array, plastic: Uint8Array, rate: number, fade: number, ticks: number, memory: boolean): Brain;
    /**
     * A needs-world brain (23 senses, synapses fixed) from its numbers: win 19 x 23, wrec 19 x 19, thr, bias, leak
     * 19 each. memory: true = the body's 5-slot memory is written to (needs.py's "memory" brains); false = the
     * control, whose three recall senses stay 0 (its "fixed" brains).
     */
    static needs_world(win: Int8Array, wrec: Int8Array, thr: Float64Array, bias: Float64Array, leak: Float64Array, ticks: number, memory: boolean): Brain;
    /**
     * A brain from its numbers, e.g. one from life.json. win: 19 x senses, row by row; wrec: 19 x 19;
     * thr, bias, leak: 19 each; plastic: 12 x senses of 0 / 1 (empty = none); rate 0 = a fixed brain.
     * game 2 (the memory world) gives a brain whose memory is ON; `Brain.memory_world` makes either kind.
     * game 3 (the needs world, 23 senses) likewise; `Brain.needs_world` makes either kind.
     */
    constructor(game: number, win: Int8Array, wrec: Int8Array, thr: Float64Array, bias: Float64Array, leak: Float64Array, plastic: Uint8Array, rate: number, fade: number, ticks: number);
    /**
     * A prediction-world brain (20 senses: the predator world's 17, then the critic's prediction and the two signs
     * of its surprise) from its numbers: win 19 x 20, wrec 19 x 19, thr, bias, leak 19 each, plastic 12 x 20
     * (empty = none). arm: 0 fixed (nothing learns), 1 critic (the prediction is learned and sensed), 2 critic +
     * actor (surprise also teaches the plastic synapses), 3 raw reward (the predator world's plasticity, no critic).
     * rate: the synapses' learning rate (arms 2 and 3); critic_rate, gamma: the critic's (arms 1 and 2).
     */
    static prediction_world(arm: number, win: Int8Array, wrec: Int8Array, thr: Float64Array, bias: Float64Array, leak: Float64Array, plastic: Uint8Array, rate: number, fade: number, critic_rate: number, gamma: number, ticks: number): Brain;
    /**
     * A brain of any size and structure, from its numbers. inter, command: how many of each (there is always 1 motor
     * neuron, the last one); structure: 0 worm, 1 deep (a middle layer of `middle` neurons between inter and command;
     * 0 = as many as command), 2 dense (every neuron may read every sense and every neuron), 3 modular (the command
     * layer cut into `loops` separate loops). With n = inter + middle + command + 1 neurons, numbered in that order:
     * win n x senses, wrec n x n, thr, bias, leak n each, plastic inter x senses (empty = none). memory: memory and
     * needs worlds, is the body's memory written to. A wire outside the structure is refused.
     * `Brain.shaped(game, true, 12, 6, 0, 0, 0, ...)` is the same brain as `new Brain(game, ...)`.
     */
    static shaped(game: number, memory: boolean, inter: number, command: number, structure: number, middle: number, loops: number, win: Int8Array, wrec: Int8Array, thr: Float64Array, bias: Float64Array, leak: Float64Array, plastic: Uint8Array, rate: number, fade: number, ticks: number): Brain;
    /**
     * this brain with its body's memory switched on or off (memory and needs worlds; other brains come back unchanged)
     */
    with_memory(memory: boolean): Brain;
    /**
     * prediction world: the brain's arm, 0 fixed, 1 critic, 2 critic + actor, 3 raw reward (every other game: 0)
     */
    readonly arm: number;
    readonly bias: Float64Array;
    /**
     * command neurons, after the inter and middle neurons; the motor neuron is the last neuron
     */
    readonly command: number;
    /**
     * prediction world: how fast the critic's weights move (0 where there is no critic)
     */
    readonly critic_rate: number;
    readonly fade: number;
    /**
     * 0 predator world, 1 first Snake, 2 memory world, 3 needs world, 4 prediction world
     */
    readonly game: number;
    /**
     * prediction world: how much less a later gain or loss counts in the prediction (0 where there is no critic)
     */
    readonly gamma: number;
    /**
     * inter neurons: neurons 0 .. inter
     */
    readonly inter: number;
    /**
     * exp(-1 / time constant in ticks), per neuron
     */
    readonly leak: Float64Array;
    /**
     * separate loops in the command layer (modular brains; otherwise 1)
     */
    readonly loops: number;
    /**
     * memory world: is the body's memory written to (always false in the other games)
     */
    readonly memory: boolean;
    /**
     * middle-layer neurons, after the inter neurons (deep brains only; otherwise 0)
     */
    readonly middle: number;
    /**
     * neurons in this brain: inter + middle + command + 1 motor (19 for the worm brain every game started with)
     */
    readonly neurons: number;
    /**
     * 12 x senses of 0 / 1: which sense-to-inter synapses may learn
     */
    readonly plastic: Uint8Array;
    /**
     * learning rate; 0 = fixed
     */
    readonly rate: number;
    /**
     * how many senses this brain reads: 17, 7, 20 or 23
     */
    readonly senses: number;
    /**
     * 0 worm, 1 deep, 2 dense, 3 modular
     */
    readonly structure: number;
    readonly thr: Float64Array;
    /**
     * neuron ticks per game move
     */
    readonly ticks: number;
    /**
     * sense-to-neuron wires, 19 x senses, row by row
     */
    readonly win: Int8Array;
    /**
     * how many wires the structure allows in all: the size of evolution's search
     */
    readonly wires_allowed: number;
    /**
     * neuron-to-neuron wires, 19 x 19: wrec[to * 19 + from]
     */
    readonly wrec: Int8Array;
}

/**
 * One evolution run. Deterministic for a seed (its own random numbers, not torch's).
 */
export class Evolution {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * the best snake of the generation just played
     */
    best_brain(): Brain;
    /**
     * The champion: of the kept snakes, the best on `games` fresh games of at most `move_cap` moves, dealt from
     * `seed` (Python: 64 games; 3,000 moves in the predator world, 6,000 in the first Snake).
     */
    champion(games: number, move_cap: number, seed: number): Brain;
    /**
     * The seed of training game `k` of generation `generation` (0 = the first): `new Life(brain, seed)` is that game.
     */
    game_seed(generation: number, k: number): number;
    /**
     * A run in the memory world. memory: true = the body's memory is written to; false = the control, whose three
     * recall senses stay 0. The other settings as `new` (memory.py's run: 128, 16, 8, 1500, synapses fixed).
     */
    static memory_world(population: number, kept: number, games: number, move_cap: number, seed: number, memory: boolean, plastic: boolean, capacitor: boolean): Evolution;
    /**
     * A run in the needs world, synapses fixed. memory: true = the body's memory is written to; false = the
     * control, whose three recall senses stay 0 (needs.py's run: 128, 16, 8, 1500).
     */
    static needs_world(population: number, kept: number, games: number, move_cap: number, seed: number, memory: boolean, capacitor: boolean): Evolution;
    /**
     * population: snakes per generation; kept: the best that are kept and bred from; games: games each snake plays
     * per generation; move_cap: longest game; plastic: synapses may learn during life (not in the first Snake);
     * capacitor: each neuron's leak is evolved (false = "instant", no neuron holds charge).
     * Python's runs: predator world 128, 16, 8, 1500; first Snake 128, 16, 8, 2000.
     * game 2 (the memory world) evolves brains whose memory is ON; `Evolution.memory_world` evolves either kind.
     * game 3 (the needs world) likewise; `Evolution.needs_world` evolves either kind.
     */
    constructor(game: number, population: number, kept: number, games: number, move_cap: number, seed: number, plastic: boolean, capacitor: boolean);
    /**
     * A run in the prediction world, no-leak neurons. arm: 0 fixed, 1 critic, 2 critic + actor, 3 raw reward (see
     * `Brain.prediction_world`). The other settings as `new` (prediction.py's run: 128, 16, 8, 1500).
     */
    static prediction_world(arm: number, population: number, kept: number, games: number, move_cap: number, seed: number): Evolution;
    /**
     * A run of brains of any size and structure, in any game. inter, command, structure, middle, loops: as
     * `Brain.shaped` (structure 0 worm, 1 deep, 2 dense, 3 modular). memory: memory and needs worlds, is the body's
     * memory written to. The other settings as `new`.
     * `Evolution.shaped(game, true, 12, 6, 0, 0, 0, ...)` is the same run as `new Evolution(game, ...)`.
     */
    static shaped(game: number, memory: boolean, inter: number, command: number, structure: number, middle: number, loops: number, population: number, kept: number, games: number, move_cap: number, seed: number, plastic: boolean, capacitor: boolean): Evolution;
    /**
     * Play one generation and breed the next. -> [best, average, best yet]: the best snake's mean moves lived
     * (first Snake: mean food eaten), the population's mean, and the highest best of any generation so far.
     */
    step_generation(): Float64Array;
    /**
     * 0 predator world, 1 first Snake, 2 memory world, 3 needs world, 4 prediction world
     */
    readonly game: number;
    /**
     * generations played so far
     */
    readonly generation: number;
    /**
     * memory and needs worlds: do the snakes of this run have their memory on
     */
    readonly memory: boolean;
    /**
     * game moves played in the last generation, all snakes and games together
     */
    readonly moves_played: number;
    /**
     * neurons in each brain of this run
     */
    readonly neurons: number;
    /**
     * how many wires evolution may set in each brain: the size of its search
     */
    readonly wires_allowed: number;
}

/**
 * One game played by one brain, a move at a time.
 */
export class Life {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * the snake's cells, head first
     */
    body(): Int32Array;
    /**
     * every neuron's charge after the last tick
     */
    charges(): Float64Array;
    /**
     * the colour dealt to food / bonus / poison / predator in this game: 0 red, 1 blue, 2 purple, 3 yellow.
     * The tone is the same number: 0 low, 1 middle, 2 high, 3 top. (The first Snake deals none: all 0.)
     * The needs world deals 5, the pond last, and a fifth colour and tone: 4 cyan.
     */
    colours(): Uint8Array;
    /**
     * Prediction world: the critic's weights now, one per world sense (17; all 0 where there is no critic). Every
     * other game: empty.
     */
    critic_weights(): Float64Array;
    /**
     * food, bonus, poison eaten so far
     */
    eaten(): Uint32Array;
    /**
     * A life in a given game, e.g. a recording's. seq: the cells food and poison appear on (first Snake: its food
     * cells); bseq: the bonus cells; colour: 4 numbers 0-3 for food / bonus / poison / predator; hunter: the
     * predator's first cell. The first Snake uses only seq and start_dir (pass empty lists and 0 for the rest).
     */
    static from_deal(brain: Brain, seq: Uint16Array, bseq: Uint16Array, start_dir: number, colour: Uint8Array, hunter: number): Life;
    /**
     * bites and bumps in the first 500 moves, moves 500-1,500, and later: [bites, bumps] x 3, then the moves
     * alive in each of the three (9 numbers; predator and memory worlds). The needs world: [bites, bumps] of the
     * whole life. The first Snake: empty.
     */
    hurts(): Uint32Array;
    /**
     * [the learned amounts added up, their sizes added up]: the checksums recorded in life.json
     */
    learned(): Float64Array;
    /**
     * A life in a given needs-world game, e.g. a recording's (the brain must be a needs-world brain). seq: the
     * cells food and poison appear on; bseq: the bonus cells; colour: 5 different numbers 0-4 for food / bonus /
     * poison / predator / pond; hunter: the predator's first cell; pond: the pond's cell.
     */
    static needs_from_deal(brain: Brain, seq: Uint16Array, bseq: Uint16Array, start_dir: number, colour: Uint8Array, hunter: number, pond: number): Life;
    /**
     * a new life of `brain` in the game dealt from `game_seed` (the engine's own deal, not a torch one)
     */
    constructor(brain: Brain, game_seed: number);
    /**
     * every neuron's output after the last tick of the last move: -1 / 0 / +1 (the 19-neuron brain: 12 inter, 6
     * command, 1 motor; a shaped brain: `brain.neurons` of them, inter, middle, command, motor)
     */
    outputs(): Float64Array;
    /**
     * What the snake remembers of each tone (0 low, 1 middle, 2 high, 3 top), -1 .. +1: the memory world's 4 slots.
     * The slot of the thing whose colour is c is remembered()[c]. All 0 while the memory is off and in the predator
     * world; the first Snake has none (empty). The needs world has 5 slots.
     */
    remembered(): Float64Array;
    /**
     * the senses the brain read on the last move (before the first move: the senses it is about to read)
     */
    senses(): Float64Array;
    /**
     * the senses of the game as it is now, which the next move will read (prediction world: senses 17-19 are not
     * worked out until that move, and read 0 here)
     */
    senses_now(): Float64Array;
    /**
     * One game move steered from outside (-1 left, 0 straight on, +1 right): the brain is not asked and does
     * not learn. For a game played by hand or by a rule. -> is the snake still alive.
     */
    steer(turn: number): boolean;
    /**
     * One game move: the brain reads the senses, ticks, turns the snake, and learns. -> is the snake still alive.
     */
    step(): boolean;
    /**
     * Prediction world, the ablation: from move `at` of this life on, nothing is learned (the critic's weights and
     * the synapses stay as they are; the prediction and the surprise are still worked out and sensed). 0 = learning
     * is off for the whole life. Has no effect in the other games.
     */
    stop_learning_at(at: number): void;
    /**
     * the cells of food / bonus / poison / predator; -1 = not on the grid now (the first Snake has only food).
     * The needs world lists 5: the pond is the last.
     */
    things(): Int32Array;
    /**
     * the sense-to-inter weights as they are now, inter neurons (12 in the worm brain) x senses of -1 / 0 / +1 (a plastic brain's change in life)
     */
    weights(): Int8Array;
    readonly alive: boolean;
    /**
     * how many plastic synapses hold a different weight from the one the snake was born with
     */
    readonly changed: number;
    /**
     * needs world: how many times the snake has stepped onto the pond (every other game: 0)
     */
    readonly drinks: number;
    /**
     * needs world: the energy reserve (predator and memory worlds: health; the first Snake: NaN)
     */
    readonly energy: number;
    /**
     * What the last move did, as bits added together: 1 ate food, 2 ate the bonus, 4 ate poison, 8 bitten by the
     * predator, 16 bumped into a wall or its body, 32 died on this move, 64 drank at the pond (needs world). 0 = nothing.
     */
    readonly event: number;
    /**
     * the head's cell
     */
    readonly head: number;
    /**
     * the heading: 0 up, 1 right, 2 down, 3 left
     */
    readonly heading: number;
    /**
     * health now (the first Snake has none: NaN). The needs world has two reserves: this is the lower of them.
     */
    readonly health: number;
    /**
     * how long the snake is (it may cover fewer cells while it is still growing out)
     */
    readonly length: number;
    /**
     * predator, memory and needs worlds: moves the snake was still alive after. First Snake: moves it made.
     */
    readonly life: number;
    /**
     * The tone that is loudest now, both ears added: 0 low, 1 middle, 2 high, 3 top. In the memory world it is the
     * slot the next move writes to if that move gives or takes 10 health or more. (The first Snake hears nothing: 0.)
     */
    readonly loudest: number;
    /**
     * moves played
     */
    readonly moves: number;
    /**
     * is the predator resting after a bite
     */
    readonly predator_resting: boolean;
    /**
     * Prediction world: the critic's prediction p on the last move, before it is kept to -1 .. +1 for sense 17
     * (0 where there is no critic, and in every other game).
     */
    readonly prediction: number;
    /**
     * Prediction world: r on the last move, what the move before it gave or took / 50 (every other game: 0).
     */
    readonly reward: number;
    /**
     * moves the snake still cannot move for, after poison
     */
    readonly stuck: number;
    /**
     * Prediction world: the surprise delta on the last move: above 0 = better than predicted, below 0 = worse
     * (0 where there is no critic, and in every other game). Senses 18 and 19 are its two signs, kept to 0 .. 1.
     */
    readonly surprise: number;
    /**
     * the last move's turn: -1 left, 0 straight on, +1 right
     */
    readonly turn: number;
    /**
     * needs world: the water reserve (every other game: NaN)
     */
    readonly water: number;
}

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_brain_free: (a: number, b: number) => void;
    readonly __wbg_evolution_free: (a: number, b: number) => void;
    readonly __wbg_life_free: (a: number, b: number) => void;
    readonly brain_arm: (a: number) => number;
    readonly brain_bias: (a: number) => [number, number];
    readonly brain_command: (a: number) => number;
    readonly brain_critic_rate: (a: number) => number;
    readonly brain_fade: (a: number) => number;
    readonly brain_game: (a: number) => number;
    readonly brain_gamma: (a: number) => number;
    readonly brain_inter: (a: number) => number;
    readonly brain_leak: (a: number) => [number, number];
    readonly brain_loops: (a: number) => number;
    readonly brain_may_read: (a: number, b: number, c: number) => number;
    readonly brain_may_sense: (a: number, b: number) => number;
    readonly brain_memory: (a: number) => number;
    readonly brain_memory_world: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number, n: number, o: number, p: number) => [number, number, number];
    readonly brain_middle: (a: number) => number;
    readonly brain_needs_world: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number) => [number, number, number];
    readonly brain_neurons: (a: number) => number;
    readonly brain_new: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number, n: number, o: number, p: number) => [number, number, number];
    readonly brain_plastic: (a: number) => [number, number];
    readonly brain_prediction_world: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number, n: number, o: number, p: number, q: number, r: number) => [number, number, number];
    readonly brain_rate: (a: number) => number;
    readonly brain_senses: (a: number) => number;
    readonly brain_shaped: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number, n: number, o: number, p: number, q: number, r: number, s: number, t: number, u: number, v: number) => [number, number, number];
    readonly brain_structure: (a: number) => number;
    readonly brain_thr: (a: number) => [number, number];
    readonly brain_ticks: (a: number) => number;
    readonly brain_win: (a: number) => [number, number];
    readonly brain_wires_allowed: (a: number) => number;
    readonly brain_with_memory: (a: number, b: number) => number;
    readonly brain_wrec: (a: number) => [number, number];
    readonly evolution_best_brain: (a: number) => number;
    readonly evolution_champion: (a: number, b: number, c: number, d: number) => number;
    readonly evolution_game: (a: number) => number;
    readonly evolution_game_seed: (a: number, b: number, c: number) => number;
    readonly evolution_generation: (a: number) => number;
    readonly evolution_memory: (a: number) => number;
    readonly evolution_memory_world: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => number;
    readonly evolution_moves_played: (a: number) => number;
    readonly evolution_needs_world: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => number;
    readonly evolution_neurons: (a: number) => number;
    readonly evolution_new: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => number;
    readonly evolution_prediction_world: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number, number];
    readonly evolution_shaped: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number, n: number) => [number, number, number];
    readonly evolution_step_generation: (a: number) => [number, number];
    readonly evolution_wires_allowed: (a: number) => number;
    readonly life_alive: (a: number) => number;
    readonly life_body: (a: number) => [number, number];
    readonly life_changed: (a: number) => number;
    readonly life_charges: (a: number) => [number, number];
    readonly life_colours: (a: number) => [number, number];
    readonly life_critic_weights: (a: number) => [number, number];
    readonly life_drinks: (a: number) => number;
    readonly life_eaten: (a: number) => [number, number];
    readonly life_energy: (a: number) => number;
    readonly life_event: (a: number) => number;
    readonly life_from_deal: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => [number, number, number];
    readonly life_head: (a: number) => number;
    readonly life_heading: (a: number) => number;
    readonly life_health: (a: number) => number;
    readonly life_hurts: (a: number) => [number, number];
    readonly life_learned: (a: number) => [number, number];
    readonly life_length: (a: number) => number;
    readonly life_life: (a: number) => number;
    readonly life_loudest: (a: number) => number;
    readonly life_moves: (a: number) => number;
    readonly life_needs_from_deal: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number) => [number, number, number];
    readonly life_new: (a: number, b: number) => number;
    readonly life_outputs: (a: number) => [number, number];
    readonly life_predator_resting: (a: number) => number;
    readonly life_prediction: (a: number) => number;
    readonly life_remembered: (a: number) => [number, number];
    readonly life_reward: (a: number) => number;
    readonly life_senses: (a: number) => [number, number];
    readonly life_senses_now: (a: number) => [number, number];
    readonly life_steer: (a: number, b: number) => number;
    readonly life_step: (a: number) => number;
    readonly life_stop_learning_at: (a: number, b: number) => void;
    readonly life_stuck: (a: number) => number;
    readonly life_surprise: (a: number) => number;
    readonly life_things: (a: number) => [number, number];
    readonly life_turn: (a: number) => number;
    readonly life_water: (a: number) => number;
    readonly life_weights: (a: number) => [number, number];
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
