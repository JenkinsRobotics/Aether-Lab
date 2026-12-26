/* @ts-self-types="./aether_lab_engine.d.ts" */

/**
 * One brain: 19 neurons, wires of -1 / 0 / +1, a threshold, a bias and a leak per neuron, and (predator and memory
 * worlds) which sense-to-inter synapses may learn during life, how fast, and how long a synapse stays "busy".
 * A memory-world brain also says whether its body's memory is on.
 */
export class Brain {
    static __wrap(ptr) {
        const obj = Object.create(Brain.prototype);
        obj.__wbg_ptr = ptr;
        BrainFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        BrainFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_brain_free(ptr, 0);
    }
    /**
     * prediction world: the brain's arm, 0 fixed, 1 critic, 2 critic + actor, 3 raw reward (every other game: 0)
     * @returns {number}
     */
    get arm() {
        const ret = wasm.brain_arm(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {Float64Array}
     */
    get bias() {
        const ret = wasm.brain_bias(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * command neurons, after the inter and middle neurons; the motor neuron is the last neuron
     * @returns {number}
     */
    get command() {
        const ret = wasm.brain_command(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * prediction world: how fast the critic's weights move (0 where there is no critic)
     * @returns {number}
     */
    get critic_rate() {
        const ret = wasm.brain_critic_rate(this.__wbg_ptr);
        return ret;
    }
    /**
     * @returns {number}
     */
    get fade() {
        const ret = wasm.brain_fade(this.__wbg_ptr);
        return ret;
    }
    /**
     * 0 predator world, 1 first Snake, 2 memory world, 3 needs world, 4 prediction world
     * @returns {number}
     */
    get game() {
        const ret = wasm.brain_game(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * prediction world: how much less a later gain or loss counts in the prediction (0 where there is no critic)
     * @returns {number}
     */
    get gamma() {
        const ret = wasm.brain_gamma(this.__wbg_ptr);
        return ret;
    }
    /**
     * inter neurons: neurons 0 .. inter
     * @returns {number}
     */
    get inter() {
        const ret = wasm.brain_inter(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * exp(-1 / time constant in ticks), per neuron
     * @returns {Float64Array}
     */
    get leak() {
        const ret = wasm.brain_leak(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * separate loops in the command layer (modular brains; otherwise 1)
     * @returns {number}
     */
    get loops() {
        const ret = wasm.brain_loops(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * does this brain's structure allow neuron `to` to read neuron `from`
     * @param {number} to
     * @param {number} from
     * @returns {boolean}
     */
    may_read(to, from) {
        const ret = wasm.brain_may_read(this.__wbg_ptr, to, from);
        return ret !== 0;
    }
    /**
     * does this brain's structure allow neuron `neuron` to read the senses
     * @param {number} neuron
     * @returns {boolean}
     */
    may_sense(neuron) {
        const ret = wasm.brain_may_sense(this.__wbg_ptr, neuron);
        return ret !== 0;
    }
    /**
     * memory world: is the body's memory written to (always false in the other games)
     * @returns {boolean}
     */
    get memory() {
        const ret = wasm.brain_memory(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * A memory-world brain (20 senses) from its numbers, as `new`. memory: true = the body's memory is written to
     * (memory.py's "memory" brains); false = the control, whose three recall senses stay 0 (its "fixed" brains).
     * @param {Int8Array} win
     * @param {Int8Array} wrec
     * @param {Float64Array} thr
     * @param {Float64Array} bias
     * @param {Float64Array} leak
     * @param {Uint8Array} plastic
     * @param {number} rate
     * @param {number} fade
     * @param {number} ticks
     * @param {boolean} memory
     * @returns {Brain}
     */
    static memory_world(win, wrec, thr, bias, leak, plastic, rate, fade, ticks, memory) {
        const ptr0 = passArray8ToWasm0(win, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passArray8ToWasm0(wrec, wasm.__wbindgen_malloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passArrayF64ToWasm0(thr, wasm.__wbindgen_malloc);
        const len2 = WASM_VECTOR_LEN;
        const ptr3 = passArrayF64ToWasm0(bias, wasm.__wbindgen_malloc);
        const len3 = WASM_VECTOR_LEN;
        const ptr4 = passArrayF64ToWasm0(leak, wasm.__wbindgen_malloc);
        const len4 = WASM_VECTOR_LEN;
        const ptr5 = passArray8ToWasm0(plastic, wasm.__wbindgen_malloc);
        const len5 = WASM_VECTOR_LEN;
        const ret = wasm.brain_memory_world(ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ptr5, len5, rate, fade, ticks, memory);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return Brain.__wrap(ret[0]);
    }
    /**
     * middle-layer neurons, after the inter neurons (deep brains only; otherwise 0)
     * @returns {number}
     */
    get middle() {
        const ret = wasm.brain_middle(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * A needs-world brain (23 senses, synapses fixed) from its numbers: win 19 x 23, wrec 19 x 19, thr, bias, leak
     * 19 each. memory: true = the body's 5-slot memory is written to (needs.py's "memory" brains); false = the
     * control, whose three recall senses stay 0 (its "fixed" brains).
     * @param {Int8Array} win
     * @param {Int8Array} wrec
     * @param {Float64Array} thr
     * @param {Float64Array} bias
     * @param {Float64Array} leak
     * @param {number} ticks
     * @param {boolean} memory
     * @returns {Brain}
     */
    static needs_world(win, wrec, thr, bias, leak, ticks, memory) {
        const ptr0 = passArray8ToWasm0(win, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passArray8ToWasm0(wrec, wasm.__wbindgen_malloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passArrayF64ToWasm0(thr, wasm.__wbindgen_malloc);
        const len2 = WASM_VECTOR_LEN;
        const ptr3 = passArrayF64ToWasm0(bias, wasm.__wbindgen_malloc);
        const len3 = WASM_VECTOR_LEN;
        const ptr4 = passArrayF64ToWasm0(leak, wasm.__wbindgen_malloc);
        const len4 = WASM_VECTOR_LEN;
        const ret = wasm.brain_needs_world(ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ticks, memory);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return Brain.__wrap(ret[0]);
    }
    /**
     * neurons in this brain: inter + middle + command + 1 motor (19 for the worm brain every game started with)
     * @returns {number}
     */
    get neurons() {
        const ret = wasm.brain_neurons(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * A brain from its numbers, e.g. one from life.json. win: 19 x senses, row by row; wrec: 19 x 19;
     * thr, bias, leak: 19 each; plastic: 12 x senses of 0 / 1 (empty = none); rate 0 = a fixed brain.
     * game 2 (the memory world) gives a brain whose memory is ON; `Brain.memory_world` makes either kind.
     * game 3 (the needs world, 23 senses) likewise; `Brain.needs_world` makes either kind.
     * @param {number} game
     * @param {Int8Array} win
     * @param {Int8Array} wrec
     * @param {Float64Array} thr
     * @param {Float64Array} bias
     * @param {Float64Array} leak
     * @param {Uint8Array} plastic
     * @param {number} rate
     * @param {number} fade
     * @param {number} ticks
     */
    constructor(game, win, wrec, thr, bias, leak, plastic, rate, fade, ticks) {
        const ptr0 = passArray8ToWasm0(win, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passArray8ToWasm0(wrec, wasm.__wbindgen_malloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passArrayF64ToWasm0(thr, wasm.__wbindgen_malloc);
        const len2 = WASM_VECTOR_LEN;
        const ptr3 = passArrayF64ToWasm0(bias, wasm.__wbindgen_malloc);
        const len3 = WASM_VECTOR_LEN;
        const ptr4 = passArrayF64ToWasm0(leak, wasm.__wbindgen_malloc);
        const len4 = WASM_VECTOR_LEN;
        const ptr5 = passArray8ToWasm0(plastic, wasm.__wbindgen_malloc);
        const len5 = WASM_VECTOR_LEN;
        const ret = wasm.brain_new(game, ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ptr5, len5, rate, fade, ticks);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        this.__wbg_ptr = ret[0];
        BrainFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * 12 x senses of 0 / 1: which sense-to-inter synapses may learn
     * @returns {Uint8Array}
     */
    get plastic() {
        const ret = wasm.brain_plastic(this.__wbg_ptr);
        var v1 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v1;
    }
    /**
     * A prediction-world brain (20 senses: the predator world's 17, then the critic's prediction and the two signs
     * of its surprise) from its numbers: win 19 x 20, wrec 19 x 19, thr, bias, leak 19 each, plastic 12 x 20
     * (empty = none). arm: 0 fixed (nothing learns), 1 critic (the prediction is learned and sensed), 2 critic +
     * actor (surprise also teaches the plastic synapses), 3 raw reward (the predator world's plasticity, no critic).
     * rate: the synapses' learning rate (arms 2 and 3); critic_rate, gamma: the critic's (arms 1 and 2).
     * @param {number} arm
     * @param {Int8Array} win
     * @param {Int8Array} wrec
     * @param {Float64Array} thr
     * @param {Float64Array} bias
     * @param {Float64Array} leak
     * @param {Uint8Array} plastic
     * @param {number} rate
     * @param {number} fade
     * @param {number} critic_rate
     * @param {number} gamma
     * @param {number} ticks
     * @returns {Brain}
     */
    static prediction_world(arm, win, wrec, thr, bias, leak, plastic, rate, fade, critic_rate, gamma, ticks) {
        const ptr0 = passArray8ToWasm0(win, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passArray8ToWasm0(wrec, wasm.__wbindgen_malloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passArrayF64ToWasm0(thr, wasm.__wbindgen_malloc);
        const len2 = WASM_VECTOR_LEN;
        const ptr3 = passArrayF64ToWasm0(bias, wasm.__wbindgen_malloc);
        const len3 = WASM_VECTOR_LEN;
        const ptr4 = passArrayF64ToWasm0(leak, wasm.__wbindgen_malloc);
        const len4 = WASM_VECTOR_LEN;
        const ptr5 = passArray8ToWasm0(plastic, wasm.__wbindgen_malloc);
        const len5 = WASM_VECTOR_LEN;
        const ret = wasm.brain_prediction_world(arm, ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ptr5, len5, rate, fade, critic_rate, gamma, ticks);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return Brain.__wrap(ret[0]);
    }
    /**
     * learning rate; 0 = fixed
     * @returns {number}
     */
    get rate() {
        const ret = wasm.brain_rate(this.__wbg_ptr);
        return ret;
    }
    /**
     * how many senses this brain reads: 17, 7, 20 or 23
     * @returns {number}
     */
    get senses() {
        const ret = wasm.brain_senses(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * A brain of any size and structure, from its numbers. inter, command: how many of each (there is always 1 motor
     * neuron, the last one); structure: 0 worm, 1 deep (a middle layer of `middle` neurons between inter and command;
     * 0 = as many as command), 2 dense (every neuron may read every sense and every neuron), 3 modular (the command
     * layer cut into `loops` separate loops). With n = inter + middle + command + 1 neurons, numbered in that order:
     * win n x senses, wrec n x n, thr, bias, leak n each, plastic inter x senses (empty = none). memory: memory and
     * needs worlds, is the body's memory written to. A wire outside the structure is refused.
     * `Brain.shaped(game, true, 12, 6, 0, 0, 0, ...)` is the same brain as `new Brain(game, ...)`.
     * @param {number} game
     * @param {boolean} memory
     * @param {number} inter
     * @param {number} command
     * @param {number} structure
     * @param {number} middle
     * @param {number} loops
     * @param {Int8Array} win
     * @param {Int8Array} wrec
     * @param {Float64Array} thr
     * @param {Float64Array} bias
     * @param {Float64Array} leak
     * @param {Uint8Array} plastic
     * @param {number} rate
     * @param {number} fade
     * @param {number} ticks
     * @returns {Brain}
     */
    static shaped(game, memory, inter, command, structure, middle, loops, win, wrec, thr, bias, leak, plastic, rate, fade, ticks) {
        const ptr0 = passArray8ToWasm0(win, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passArray8ToWasm0(wrec, wasm.__wbindgen_malloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passArrayF64ToWasm0(thr, wasm.__wbindgen_malloc);
        const len2 = WASM_VECTOR_LEN;
        const ptr3 = passArrayF64ToWasm0(bias, wasm.__wbindgen_malloc);
        const len3 = WASM_VECTOR_LEN;
        const ptr4 = passArrayF64ToWasm0(leak, wasm.__wbindgen_malloc);
        const len4 = WASM_VECTOR_LEN;
        const ptr5 = passArray8ToWasm0(plastic, wasm.__wbindgen_malloc);
        const len5 = WASM_VECTOR_LEN;
        const ret = wasm.brain_shaped(game, memory, inter, command, structure, middle, loops, ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4, ptr5, len5, rate, fade, ticks);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return Brain.__wrap(ret[0]);
    }
    /**
     * 0 worm, 1 deep, 2 dense, 3 modular
     * @returns {number}
     */
    get structure() {
        const ret = wasm.brain_structure(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * @returns {Float64Array}
     */
    get thr() {
        const ret = wasm.brain_thr(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * neuron ticks per game move
     * @returns {number}
     */
    get ticks() {
        const ret = wasm.brain_ticks(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * sense-to-neuron wires, 19 x senses, row by row
     * @returns {Int8Array}
     */
    get win() {
        const ret = wasm.brain_win(this.__wbg_ptr);
        var v1 = getArrayI8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v1;
    }
    /**
     * how many wires the structure allows in all: the size of evolution's search
     * @returns {number}
     */
    get wires_allowed() {
        const ret = wasm.brain_wires_allowed(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * this brain with its body's memory switched on or off (memory and needs worlds; other brains come back unchanged)
     * @param {boolean} memory
     * @returns {Brain}
     */
    with_memory(memory) {
        const ret = wasm.brain_with_memory(this.__wbg_ptr, memory);
        return Brain.__wrap(ret);
    }
    /**
     * neuron-to-neuron wires, 19 x 19: wrec[to * 19 + from]
     * @returns {Int8Array}
     */
    get wrec() {
        const ret = wasm.brain_wrec(this.__wbg_ptr);
        var v1 = getArrayI8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v1;
    }
}
if (Symbol.dispose) Brain.prototype[Symbol.dispose] = Brain.prototype.free;

/**
 * One evolution run. Deterministic for a seed (its own random numbers, not torch's).
 */
export class Evolution {
    static __wrap(ptr) {
        const obj = Object.create(Evolution.prototype);
        obj.__wbg_ptr = ptr;
        EvolutionFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        EvolutionFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_evolution_free(ptr, 0);
    }
    /**
     * the best snake of the generation just played
     * @returns {Brain}
     */
    best_brain() {
        const ret = wasm.evolution_best_brain(this.__wbg_ptr);
        return Brain.__wrap(ret);
    }
    /**
     * The champion: of the kept snakes, the best on `games` fresh games of at most `move_cap` moves, dealt from
     * `seed` (Python: 64 games; 3,000 moves in the predator world, 6,000 in the first Snake).
     * @param {number} games
     * @param {number} move_cap
     * @param {number} seed
     * @returns {Brain}
     */
    champion(games, move_cap, seed) {
        const ret = wasm.evolution_champion(this.__wbg_ptr, games, move_cap, seed);
        return Brain.__wrap(ret);
    }
    /**
     * 0 predator world, 1 first Snake, 2 memory world, 3 needs world, 4 prediction world
     * @returns {number}
     */
    get game() {
        const ret = wasm.evolution_game(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * The seed of training game `k` of generation `generation` (0 = the first): `new Life(brain, seed)` is that game.
     * @param {number} generation
     * @param {number} k
     * @returns {number}
     */
    game_seed(generation, k) {
        const ret = wasm.evolution_game_seed(this.__wbg_ptr, generation, k);
        return ret >>> 0;
    }
    /**
     * generations played so far
     * @returns {number}
     */
    get generation() {
        const ret = wasm.evolution_generation(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * memory and needs worlds: do the snakes of this run have their memory on
     * @returns {boolean}
     */
    get memory() {
        const ret = wasm.evolution_memory(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * A run in the memory world. memory: true = the body's memory is written to; false = the control, whose three
     * recall senses stay 0. The other settings as `new` (memory.py's run: 128, 16, 8, 1500, synapses fixed).
     * @param {number} population
     * @param {number} kept
     * @param {number} games
     * @param {number} move_cap
     * @param {number} seed
     * @param {boolean} memory
     * @param {boolean} plastic
     * @param {boolean} capacitor
     * @returns {Evolution}
     */
    static memory_world(population, kept, games, move_cap, seed, memory, plastic, capacitor) {
        const ret = wasm.evolution_memory_world(population, kept, games, move_cap, seed, memory, plastic, capacitor);
        return Evolution.__wrap(ret);
    }
    /**
     * game moves played in the last generation, all snakes and games together
     * @returns {number}
     */
    get moves_played() {
        const ret = wasm.evolution_moves_played(this.__wbg_ptr);
        return ret;
    }
    /**
     * A run in the needs world, synapses fixed. memory: true = the body's memory is written to; false = the
     * control, whose three recall senses stay 0 (needs.py's run: 128, 16, 8, 1500).
     * @param {number} population
     * @param {number} kept
     * @param {number} games
     * @param {number} move_cap
     * @param {number} seed
     * @param {boolean} memory
     * @param {boolean} capacitor
     * @returns {Evolution}
     */
    static needs_world(population, kept, games, move_cap, seed, memory, capacitor) {
        const ret = wasm.evolution_needs_world(population, kept, games, move_cap, seed, memory, capacitor);
        return Evolution.__wrap(ret);
    }
    /**
     * neurons in each brain of this run
     * @returns {number}
     */
    get neurons() {
        const ret = wasm.evolution_neurons(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * population: snakes per generation; kept: the best that are kept and bred from; games: games each snake plays
     * per generation; move_cap: longest game; plastic: synapses may learn during life (not in the first Snake);
     * capacitor: each neuron's leak is evolved (false = "instant", no neuron holds charge).
     * Python's runs: predator world 128, 16, 8, 1500; first Snake 128, 16, 8, 2000.
     * game 2 (the memory world) evolves brains whose memory is ON; `Evolution.memory_world` evolves either kind.
     * game 3 (the needs world) likewise; `Evolution.needs_world` evolves either kind.
     * @param {number} game
     * @param {number} population
     * @param {number} kept
     * @param {number} games
     * @param {number} move_cap
     * @param {number} seed
     * @param {boolean} plastic
     * @param {boolean} capacitor
     */
    constructor(game, population, kept, games, move_cap, seed, plastic, capacitor) {
        const ret = wasm.evolution_new(game, population, kept, games, move_cap, seed, plastic, capacitor);
        this.__wbg_ptr = ret;
        EvolutionFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * A run in the prediction world, no-leak neurons. arm: 0 fixed, 1 critic, 2 critic + actor, 3 raw reward (see
     * `Brain.prediction_world`). The other settings as `new` (prediction.py's run: 128, 16, 8, 1500).
     * @param {number} arm
     * @param {number} population
     * @param {number} kept
     * @param {number} games
     * @param {number} move_cap
     * @param {number} seed
     * @returns {Evolution}
     */
    static prediction_world(arm, population, kept, games, move_cap, seed) {
        const ret = wasm.evolution_prediction_world(arm, population, kept, games, move_cap, seed);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return Evolution.__wrap(ret[0]);
    }
    /**
     * A run of brains of any size and structure, in any game. inter, command, structure, middle, loops: as
     * `Brain.shaped` (structure 0 worm, 1 deep, 2 dense, 3 modular). memory: memory and needs worlds, is the body's
     * memory written to. The other settings as `new`.
     * `Evolution.shaped(game, true, 12, 6, 0, 0, 0, ...)` is the same run as `new Evolution(game, ...)`.
     * @param {number} game
     * @param {boolean} memory
     * @param {number} inter
     * @param {number} command
     * @param {number} structure
     * @param {number} middle
     * @param {number} loops
     * @param {number} population
     * @param {number} kept
     * @param {number} games
     * @param {number} move_cap
     * @param {number} seed
     * @param {boolean} plastic
     * @param {boolean} capacitor
     * @returns {Evolution}
     */
    static shaped(game, memory, inter, command, structure, middle, loops, population, kept, games, move_cap, seed, plastic, capacitor) {
        const ret = wasm.evolution_shaped(game, memory, inter, command, structure, middle, loops, population, kept, games, move_cap, seed, plastic, capacitor);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return Evolution.__wrap(ret[0]);
    }
    /**
     * Play one generation and breed the next. -> [best, average, best yet]: the best snake's mean moves lived
     * (first Snake: mean food eaten), the population's mean, and the highest best of any generation so far.
     * @returns {Float64Array}
     */
    step_generation() {
        const ret = wasm.evolution_step_generation(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * how many wires evolution may set in each brain: the size of its search
     * @returns {number}
     */
    get wires_allowed() {
        const ret = wasm.evolution_wires_allowed(this.__wbg_ptr);
        return ret >>> 0;
    }
}
if (Symbol.dispose) Evolution.prototype[Symbol.dispose] = Evolution.prototype.free;

/**
 * One game played by one brain, a move at a time.
 */
export class Life {
    static __wrap(ptr) {
        const obj = Object.create(Life.prototype);
        obj.__wbg_ptr = ptr;
        LifeFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        LifeFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_life_free(ptr, 0);
    }
    /**
     * @returns {boolean}
     */
    get alive() {
        const ret = wasm.life_alive(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * the snake's cells, head first
     * @returns {Int32Array}
     */
    body() {
        const ret = wasm.life_body(this.__wbg_ptr);
        var v1 = getArrayI32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * how many plastic synapses hold a different weight from the one the snake was born with
     * @returns {number}
     */
    get changed() {
        const ret = wasm.life_changed(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * every neuron's charge after the last tick
     * @returns {Float64Array}
     */
    charges() {
        const ret = wasm.life_charges(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * the colour dealt to food / bonus / poison / predator in this game: 0 red, 1 blue, 2 purple, 3 yellow.
     * The tone is the same number: 0 low, 1 middle, 2 high, 3 top. (The first Snake deals none: all 0.)
     * The needs world deals 5, the pond last, and a fifth colour and tone: 4 cyan.
     * @returns {Uint8Array}
     */
    colours() {
        const ret = wasm.life_colours(this.__wbg_ptr);
        var v1 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v1;
    }
    /**
     * Prediction world: the critic's weights now, one per world sense (17; all 0 where there is no critic). Every
     * other game: empty.
     * @returns {Float64Array}
     */
    critic_weights() {
        const ret = wasm.life_critic_weights(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * needs world: how many times the snake has stepped onto the pond (every other game: 0)
     * @returns {number}
     */
    get drinks() {
        const ret = wasm.life_drinks(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * food, bonus, poison eaten so far
     * @returns {Uint32Array}
     */
    eaten() {
        const ret = wasm.life_eaten(this.__wbg_ptr);
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * needs world: the energy reserve (predator and memory worlds: health; the first Snake: NaN)
     * @returns {number}
     */
    get energy() {
        const ret = wasm.life_energy(this.__wbg_ptr);
        return ret;
    }
    /**
     * What the last move did, as bits added together: 1 ate food, 2 ate the bonus, 4 ate poison, 8 bitten by the
     * predator, 16 bumped into a wall or its body, 32 died on this move, 64 drank at the pond (needs world). 0 = nothing.
     * @returns {number}
     */
    get event() {
        const ret = wasm.life_event(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * A life in a given game, e.g. a recording's. seq: the cells food and poison appear on (first Snake: its food
     * cells); bseq: the bonus cells; colour: 4 numbers 0-3 for food / bonus / poison / predator; hunter: the
     * predator's first cell. The first Snake uses only seq and start_dir (pass empty lists and 0 for the rest).
     * @param {Brain} brain
     * @param {Uint16Array} seq
     * @param {Uint16Array} bseq
     * @param {number} start_dir
     * @param {Uint8Array} colour
     * @param {number} hunter
     * @returns {Life}
     */
    static from_deal(brain, seq, bseq, start_dir, colour, hunter) {
        _assertClass(brain, Brain);
        const ptr0 = passArray16ToWasm0(seq, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passArray16ToWasm0(bseq, wasm.__wbindgen_malloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passArray8ToWasm0(colour, wasm.__wbindgen_malloc);
        const len2 = WASM_VECTOR_LEN;
        const ret = wasm.life_from_deal(brain.__wbg_ptr, ptr0, len0, ptr1, len1, start_dir, ptr2, len2, hunter);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return Life.__wrap(ret[0]);
    }
    /**
     * the head's cell
     * @returns {number}
     */
    get head() {
        const ret = wasm.life_head(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * the heading: 0 up, 1 right, 2 down, 3 left
     * @returns {number}
     */
    get heading() {
        const ret = wasm.life_heading(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * health now (the first Snake has none: NaN). The needs world has two reserves: this is the lower of them.
     * @returns {number}
     */
    get health() {
        const ret = wasm.life_health(this.__wbg_ptr);
        return ret;
    }
    /**
     * bites and bumps in the first 500 moves, moves 500-1,500, and later: [bites, bumps] x 3, then the moves
     * alive in each of the three (9 numbers; predator and memory worlds). The needs world: [bites, bumps] of the
     * whole life. The first Snake: empty.
     * @returns {Uint32Array}
     */
    hurts() {
        const ret = wasm.life_hurts(this.__wbg_ptr);
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * [the learned amounts added up, their sizes added up]: the checksums recorded in life.json
     * @returns {Float64Array}
     */
    learned() {
        const ret = wasm.life_learned(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * how long the snake is (it may cover fewer cells while it is still growing out)
     * @returns {number}
     */
    get length() {
        const ret = wasm.life_length(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * predator, memory and needs worlds: moves the snake was still alive after. First Snake: moves it made.
     * @returns {number}
     */
    get life() {
        const ret = wasm.life_life(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * The tone that is loudest now, both ears added: 0 low, 1 middle, 2 high, 3 top. In the memory world it is the
     * slot the next move writes to if that move gives or takes 10 health or more. (The first Snake hears nothing: 0.)
     * @returns {number}
     */
    get loudest() {
        const ret = wasm.life_loudest(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * moves played
     * @returns {number}
     */
    get moves() {
        const ret = wasm.life_moves(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * A life in a given needs-world game, e.g. a recording's (the brain must be a needs-world brain). seq: the
     * cells food and poison appear on; bseq: the bonus cells; colour: 5 different numbers 0-4 for food / bonus /
     * poison / predator / pond; hunter: the predator's first cell; pond: the pond's cell.
     * @param {Brain} brain
     * @param {Uint16Array} seq
     * @param {Uint16Array} bseq
     * @param {number} start_dir
     * @param {Uint8Array} colour
     * @param {number} hunter
     * @param {number} pond
     * @returns {Life}
     */
    static needs_from_deal(brain, seq, bseq, start_dir, colour, hunter, pond) {
        _assertClass(brain, Brain);
        const ptr0 = passArray16ToWasm0(seq, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ptr1 = passArray16ToWasm0(bseq, wasm.__wbindgen_malloc);
        const len1 = WASM_VECTOR_LEN;
        const ptr2 = passArray8ToWasm0(colour, wasm.__wbindgen_malloc);
        const len2 = WASM_VECTOR_LEN;
        const ret = wasm.life_needs_from_deal(brain.__wbg_ptr, ptr0, len0, ptr1, len1, start_dir, ptr2, len2, hunter, pond);
        if (ret[2]) {
            throw takeFromExternrefTable0(ret[1]);
        }
        return Life.__wrap(ret[0]);
    }
    /**
     * a new life of `brain` in the game dealt from `game_seed` (the engine's own deal, not a torch one)
     * @param {Brain} brain
     * @param {number} game_seed
     */
    constructor(brain, game_seed) {
        _assertClass(brain, Brain);
        const ret = wasm.life_new(brain.__wbg_ptr, game_seed);
        this.__wbg_ptr = ret;
        LifeFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * every neuron's output after the last tick of the last move: -1 / 0 / +1 (the 19-neuron brain: 12 inter, 6
     * command, 1 motor; a shaped brain: `brain.neurons` of them, inter, middle, command, motor)
     * @returns {Float64Array}
     */
    outputs() {
        const ret = wasm.life_outputs(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * is the predator resting after a bite
     * @returns {boolean}
     */
    get predator_resting() {
        const ret = wasm.life_predator_resting(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * Prediction world: the critic's prediction p on the last move, before it is kept to -1 .. +1 for sense 17
     * (0 where there is no critic, and in every other game).
     * @returns {number}
     */
    get prediction() {
        const ret = wasm.life_prediction(this.__wbg_ptr);
        return ret;
    }
    /**
     * What the snake remembers of each tone (0 low, 1 middle, 2 high, 3 top), -1 .. +1: the memory world's 4 slots.
     * The slot of the thing whose colour is c is remembered()[c]. All 0 while the memory is off and in the predator
     * world; the first Snake has none (empty). The needs world has 5 slots.
     * @returns {Float64Array}
     */
    remembered() {
        const ret = wasm.life_remembered(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * Prediction world: r on the last move, what the move before it gave or took / 50 (every other game: 0).
     * @returns {number}
     */
    get reward() {
        const ret = wasm.life_reward(this.__wbg_ptr);
        return ret;
    }
    /**
     * the senses the brain read on the last move (before the first move: the senses it is about to read)
     * @returns {Float64Array}
     */
    senses() {
        const ret = wasm.life_senses(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * the senses of the game as it is now, which the next move will read (prediction world: senses 17-19 are not
     * worked out until that move, and read 0 here)
     * @returns {Float64Array}
     */
    senses_now() {
        const ret = wasm.life_senses_now(this.__wbg_ptr);
        var v1 = getArrayF64FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 8, 8);
        return v1;
    }
    /**
     * One game move steered from outside (-1 left, 0 straight on, +1 right): the brain is not asked and does
     * not learn. For a game played by hand or by a rule. -> is the snake still alive.
     * @param {number} turn
     * @returns {boolean}
     */
    steer(turn) {
        const ret = wasm.life_steer(this.__wbg_ptr, turn);
        return ret !== 0;
    }
    /**
     * One game move: the brain reads the senses, ticks, turns the snake, and learns. -> is the snake still alive.
     * @returns {boolean}
     */
    step() {
        const ret = wasm.life_step(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * Prediction world, the ablation: from move `at` of this life on, nothing is learned (the critic's weights and
     * the synapses stay as they are; the prediction and the surprise are still worked out and sensed). 0 = learning
     * is off for the whole life. Has no effect in the other games.
     * @param {number} at
     */
    stop_learning_at(at) {
        wasm.life_stop_learning_at(this.__wbg_ptr, at);
    }
    /**
     * moves the snake still cannot move for, after poison
     * @returns {number}
     */
    get stuck() {
        const ret = wasm.life_stuck(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Prediction world: the surprise delta on the last move: above 0 = better than predicted, below 0 = worse
     * (0 where there is no critic, and in every other game). Senses 18 and 19 are its two signs, kept to 0 .. 1.
     * @returns {number}
     */
    get surprise() {
        const ret = wasm.life_surprise(this.__wbg_ptr);
        return ret;
    }
    /**
     * the cells of food / bonus / poison / predator; -1 = not on the grid now (the first Snake has only food).
     * The needs world lists 5: the pond is the last.
     * @returns {Int32Array}
     */
    things() {
        const ret = wasm.life_things(this.__wbg_ptr);
        var v1 = getArrayI32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * the last move's turn: -1 left, 0 straight on, +1 right
     * @returns {number}
     */
    get turn() {
        const ret = wasm.life_turn(this.__wbg_ptr);
        return ret;
    }
    /**
     * needs world: the water reserve (every other game: NaN)
     * @returns {number}
     */
    get water() {
        const ret = wasm.life_water(this.__wbg_ptr);
        return ret;
    }
    /**
     * the sense-to-inter weights as they are now, inter neurons (12 in the worm brain) x senses of -1 / 0 / +1 (a plastic brain's change in life)
     * @returns {Int8Array}
     */
    weights() {
        const ret = wasm.life_weights(this.__wbg_ptr);
        var v1 = getArrayI8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v1;
    }
}
if (Symbol.dispose) Life.prototype[Symbol.dispose] = Life.prototype.free;
function __wbg_get_imports() {
    const import0 = {
        __proto__: null,
        __wbg_Error_30c8987f7c2ed4e2: function(arg0, arg1) {
            const ret = Error(getStringFromWasm0(arg0, arg1));
            return ret;
        },
        __wbg___wbindgen_throw_41e9ee4f547fc59a: function(arg0, arg1) {
            throw new Error(getStringFromWasm0(arg0, arg1));
        },
        __wbindgen_init_externref_table: function() {
            const table = wasm.__wbindgen_externrefs;
            const offset = table.grow(4);
            table.set(0, undefined);
            table.set(offset + 0, undefined);
            table.set(offset + 1, null);
            table.set(offset + 2, true);
            table.set(offset + 3, false);
        },
    };
    return {
        __proto__: null,
        "./aether_lab_engine_bg.js": import0,
    };
}

const BrainFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_brain_free(ptr, 1));
const EvolutionFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_evolution_free(ptr, 1));
const LifeFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_life_free(ptr, 1));

function _assertClass(instance, klass) {
    if (!(instance instanceof klass)) {
        throw new Error(`expected instance of ${klass.name}`);
    }
}

function getArrayF64FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getFloat64ArrayMemory0().subarray(ptr / 8, ptr / 8 + len);
}

function getArrayI32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getInt32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

function getArrayI8FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getInt8ArrayMemory0().subarray(ptr / 1, ptr / 1 + len);
}

function getArrayU32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

function getArrayU8FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint8ArrayMemory0().subarray(ptr / 1, ptr / 1 + len);
}

let cachedFloat64ArrayMemory0 = null;
function getFloat64ArrayMemory0() {
    if (cachedFloat64ArrayMemory0 === null || cachedFloat64ArrayMemory0.byteLength === 0) {
        cachedFloat64ArrayMemory0 = new Float64Array(wasm.memory.buffer);
    }
    return cachedFloat64ArrayMemory0;
}

let cachedInt32ArrayMemory0 = null;
function getInt32ArrayMemory0() {
    if (cachedInt32ArrayMemory0 === null || cachedInt32ArrayMemory0.byteLength === 0) {
        cachedInt32ArrayMemory0 = new Int32Array(wasm.memory.buffer);
    }
    return cachedInt32ArrayMemory0;
}

let cachedInt8ArrayMemory0 = null;
function getInt8ArrayMemory0() {
    if (cachedInt8ArrayMemory0 === null || cachedInt8ArrayMemory0.byteLength === 0) {
        cachedInt8ArrayMemory0 = new Int8Array(wasm.memory.buffer);
    }
    return cachedInt8ArrayMemory0;
}

function getStringFromWasm0(ptr, len) {
    return decodeText(ptr >>> 0, len);
}

let cachedUint16ArrayMemory0 = null;
function getUint16ArrayMemory0() {
    if (cachedUint16ArrayMemory0 === null || cachedUint16ArrayMemory0.byteLength === 0) {
        cachedUint16ArrayMemory0 = new Uint16Array(wasm.memory.buffer);
    }
    return cachedUint16ArrayMemory0;
}

let cachedUint32ArrayMemory0 = null;
function getUint32ArrayMemory0() {
    if (cachedUint32ArrayMemory0 === null || cachedUint32ArrayMemory0.byteLength === 0) {
        cachedUint32ArrayMemory0 = new Uint32Array(wasm.memory.buffer);
    }
    return cachedUint32ArrayMemory0;
}

let cachedUint8ArrayMemory0 = null;
function getUint8ArrayMemory0() {
    if (cachedUint8ArrayMemory0 === null || cachedUint8ArrayMemory0.byteLength === 0) {
        cachedUint8ArrayMemory0 = new Uint8Array(wasm.memory.buffer);
    }
    return cachedUint8ArrayMemory0;
}

function passArray16ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 2, 2) >>> 0;
    getUint16ArrayMemory0().set(arg, ptr / 2);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArray8ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 1, 1) >>> 0;
    getUint8ArrayMemory0().set(arg, ptr / 1);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArrayF64ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 8, 8) >>> 0;
    getFloat64ArrayMemory0().set(arg, ptr / 8);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function takeFromExternrefTable0(idx) {
    const value = wasm.__wbindgen_externrefs.get(idx);
    wasm.__externref_table_dealloc(idx);
    return value;
}

let cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true, fatal: true });
cachedTextDecoder.decode();
const MAX_SAFARI_DECODE_BYTES = 2146435072;
let numBytesDecoded = 0;
function decodeText(ptr, len) {
    numBytesDecoded += len;
    if (numBytesDecoded >= MAX_SAFARI_DECODE_BYTES) {
        cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true, fatal: true });
        cachedTextDecoder.decode();
        numBytesDecoded = len;
    }
    return cachedTextDecoder.decode(getUint8ArrayMemory0().subarray(ptr, ptr + len));
}

let WASM_VECTOR_LEN = 0;

let wasmModule, wasmInstance, wasm;
function __wbg_finalize_init(instance, module) {
    wasmInstance = instance;
    wasm = instance.exports;
    wasmModule = module;
    cachedFloat64ArrayMemory0 = null;
    cachedInt32ArrayMemory0 = null;
    cachedInt8ArrayMemory0 = null;
    cachedUint16ArrayMemory0 = null;
    cachedUint32ArrayMemory0 = null;
    cachedUint8ArrayMemory0 = null;
    wasm.__wbindgen_start();
    return wasm;
}

async function __wbg_load(module, imports) {
    if (typeof Response === 'function' && module instanceof Response) {
        if (!module.ok) {
            throw new Error(`failed to fetch Wasm: ${module.status} ${module.statusText} fetching '${module.url}'`);
        }

        if (typeof WebAssembly.instantiateStreaming === 'function') {
            try {
                return await WebAssembly.instantiateStreaming(module, imports);
            } catch (e) {
                const validResponse = expectedResponseType(module.type);

                if (validResponse && module.headers.get('Content-Type') !== 'application/wasm') {
                    console.warn("`WebAssembly.instantiateStreaming` failed because your server does not serve Wasm with `application/wasm` MIME type. Falling back to `WebAssembly.instantiate` which is slower. Original error:\n", e);

                } else { throw e; }
            }
        }

        const bytes = await module.arrayBuffer();
        return await WebAssembly.instantiate(bytes, imports);
    } else {
        const instance = await WebAssembly.instantiate(module, imports);

        if (instance instanceof WebAssembly.Instance) {
            return { instance, module };
        } else {
            return instance;
        }
    }

    function expectedResponseType(type) {
        switch (type) {
            case 'basic': case 'cors': case 'default': return true;
        }
        return false;
    }
}

function initSync(module) {
    if (wasm !== undefined) return wasm;


    if (module !== undefined) {
        if (Object.getPrototypeOf(module) === Object.prototype) {
            ({module} = module)
        } else {
            console.warn('using deprecated parameters for `initSync()`; pass a single object instead')
        }
    }

    const imports = __wbg_get_imports();
    if (!(module instanceof WebAssembly.Module)) {
        module = new WebAssembly.Module(module);
    }
    const instance = new WebAssembly.Instance(module, imports);
    return __wbg_finalize_init(instance, module);
}

async function __wbg_init(module_or_path) {
    if (wasm !== undefined) return wasm;


    if (module_or_path !== undefined) {
        if (Object.getPrototypeOf(module_or_path) === Object.prototype) {
            ({module_or_path} = module_or_path)
        } else {
            console.warn('using deprecated parameters for the initialization function; pass a single object instead')
        }
    }

    if (module_or_path === undefined) {
        module_or_path = new URL('aether_lab_engine_bg.wasm', import.meta.url);
    }
    const imports = __wbg_get_imports();

    if (typeof module_or_path === 'string' || (typeof Request === 'function' && module_or_path instanceof Request) || (typeof URL === 'function' && module_or_path instanceof URL)) {
        module_or_path = fetch(module_or_path);
    }

    const { instance, module } = await __wbg_load(await module_or_path, imports);

    return __wbg_finalize_init(instance, module);
}

export { initSync, __wbg_init as default };
