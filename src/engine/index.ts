/** Aether Lab's worm engine: the worm games, their 19-neuron brain and its evolution, in WebAssembly.
 *  The Rust source is engine/ (build: engine/build.sh); pkg/ is its built copy and ships with the app.
 *
 *    await loadEngine();
 *    const evo = new Evolution(GAME.predator, 128, 16, 8, 1500, seed, true, true);
 *    const [best, average, bestYet] = evo.step_generation();
 *    const life = new Life(evo.best_brain(), evo.game_seed(evo.generation - 1, 0));
 *    while (life.step()) draw(life.head, life.body(), life.things(), life.outputs());
 *
 *  The memory world (GAME.memory) is the predator world plus a 4-slot memory in the snake's body and 3 senses that
 *  read it (20 senses). The memory is a setting of the brain: on, or off (the control, its 3 recall senses stay 0).
 *
 *    const evo = Evolution.memory_world(128, 16, 8, 1500, seed, true, false, false);   // memory on, fixed synapses, no-leak neurons
 *    const life = new Life(evo.best_brain(), seed);          // or evo.best_brain().with_memory(false)
 *    life.remembered();                                      // 4 numbers -1..+1, one per tone; a thing's slot is its colour number
 *    life.loudest;                                           // the tone the next strong experience will be written to
 *
 *  The needs world (GAME.needs) has two reserves, energy and water (the snake dies when either is empty), a fifth
 *  thing - a pond at a fixed cell that fills the water - five colours and tones, 23 senses and a 5-slot memory.
 *
 *    const evo = Evolution.needs_world(128, 16, 8, 1500, seed, true, false);           // memory on, no-leak neurons
 *    const life = new Life(evo.best_brain(), seed);
 *    life.energy; life.water; life.drinks;                   // life.health is the lower of the two reserves
 *    life.things();                                          // 5 cells: food, bonus, poison, predator, pond
 *
 *  A brain's size and structure are a setting (the default everywhere above is the 19-neuron worm brain: 12 inter,
 *  6 command, 1 motor). `Evolution.shaped` and `Brain.shaped` take the numbers of inter and command neurons and a
 *  STRUCTURE; neurons are numbered inter, then middle (deep only), then command, then the 1 motor neuron (the last).
 *
 *    const evo = Evolution.shaped(GAME.memory, true, 24, 12, STRUCTURE.modular, 0, 3, 128, 16, 8, 1500, seed, false, false);
 *    const brain = evo.best_brain();                         // brain.neurons, .inter, .middle, .command, .loops, .structure
 *    brain.may_read(to, from); brain.may_sense(neuron);      // the wires this structure allows; brain.wires_allowed counts them
 *    new Life(brain, seed).outputs();                        // brain.neurons numbers
 *
 *  The prediction world (GAME.prediction) is the predator world plus a learning mechanism that changes weights during
 *  a life (labs/games-worm/ep07_prediction/prediction.py): a critic with one weight per world sense predicts how
 *  things will go, the SURPRISE (what happened against what was predicted) teaches the critic and, in the full arm,
 *  the brain's plastic synapses, and the brain reads the prediction and the surprise's two signs as senses 17-19.
 *
 *    const evo = Evolution.prediction_world(ARM.criticActor, 128, 16, 8, 1500, seed);
 *    const life = new Life(evo.best_brain(), seed);
 *    life.step(); life.prediction; life.surprise; life.reward;     // p, delta and r of that move, for a gauge and a meter
 *    life.critic_weights();                                        // 17 numbers, one per world sense
 *    life.stop_learning_at(500);                                   // the ablation: 0 = learning off for the whole life
 *
 *  Objects made by the engine hold memory inside it: call .free() on a Brain, Evolution or Life you are done with. */
import init, { Brain, Evolution, Life } from "./pkg/aether_lab_engine.js";

export { Brain, Evolution, Life };

/** which game: the predator world (17 senses, health), the first Snake (7 senses, food only), the memory world
 *  (the predator world with a one-shot memory, 20 senses), the needs world (energy and water, a pond, 23 senses), or
 *  the prediction world (the predator world with a critic's prediction and surprise, 20 senses) */
export const GAME = { predator: 0, snake: 1, memory: 2, needs: 3, prediction: 4 } as const;
/** how many senses each game's brain reads, by GAME number */
export const SENSES = [17, 7, 20, 23, 20] as const;
/** the prediction world's arms, for `Evolution.prediction_world` and `Brain.prediction_world`: fixed - nothing learns;
 *  critic - the prediction is learned and sensed; criticActor - surprise also teaches the plastic synapses;
 *  rawReward - the predator world's plasticity (the raw gain or loss teaches), no critic */
export const ARM = { fixed: 0, critic: 1, criticActor: 2, rawReward: 3 } as const;
/** the same, by number, as prediction.py names them */
export const ARMS = ["fixed", "critic", "critic + actor", "raw reward"] as const;
/** the memory world: a move that gives or takes this much health or more is remembered; this much counts as -1 or +1 */
export const MEMORY = { strong: 10, full: 30 } as const;
/** `life.event` is these bits added together: a snake can eat and be bitten on the same move */
export const EVENT = { food: 1, bonus: 2, poison: 4, bitten: 8, bumped: 16, died: 32, drank: 64 } as const;
/** what `life.things()` and `life.colours()` list, in order */
export const THINGS = ["food", "bonus", "poison", "predator"] as const;
/** the same for a needs-world life: the pond is the fifth thing, and cyan (4) the fifth colour and tone */
export const NEEDS_THINGS = ["food", "bonus", "poison", "predator", "pond"] as const;
/** the 19-neuron worm brain's numbers (a shaped brain says its own: `brain.neurons`, `brain.inter`, `brain.command`;
 *  its motor neuron is neuron `brain.neurons - 1`) */
export const GRID = 64, NEURONS = 19, INTER = 12, COMMAND = 6, MOTOR = 18;
/** how a brain's neurons may be wired, for `Brain.shaped` and `Evolution.shaped`:
 *  worm - inter neurons read the senses, command neurons read inter and each other, the motor reads command;
 *  deep - one more layer: middle neurons read inter, command neurons read middle and each other;
 *  dense - every neuron may read every sense and every neuron;
 *  modular - the command layer is cut into separate loops; a command neuron reads inter and its own loop only */
export const STRUCTURE = { worm: 0, deep: 1, dense: 2, modular: 3 } as const;
/** the same, by number */
export const STRUCTURES = ["worm", "deep", "dense", "modular"] as const;

let ready: Promise<void> | undefined;
/** Load the engine once; every later call returns the same promise. With no argument the .wasm is fetched from
 *  beside this file, by a relative address, so the app works from static files in any folder. A test in Node passes
 *  the file's bytes instead. */
export function loadEngine(wasm?: BufferSource | WebAssembly.Module | URL | Response | Promise<Response>): Promise<void> {
  ready ??= init({ module_or_path: wasm ?? new URL("./pkg/aether_lab_engine_bg.wasm", import.meta.url) }).then(() => undefined);
  return ready;
}
