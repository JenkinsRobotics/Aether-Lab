//! Aether Lab's worm engine: the worm games, their 19-neuron brain, the plastic synapse rule and evolution.
//!
//! The specification is the Python experiments (labs/games-worm/ep03_snake_predator/predator.py,
//! labs/games-worm/ep01_snake/snake.py and, for the memory world, labs/games-worm/ep04_snake_memory/memory.py).
//! tests/replay.rs replays the recordings that the REAL Python neuron made (src/worm/life.json, src/worm/brain.json,
//! tests/real_neuron.json, tests/real_memory.json) turn for turn. The needs world (game 3) is
//! labs/games-worm/ep05_snake_needs/needs.py; tests/replay_needs.rs replays tests/real_needs.json.
//!
//! The brain's size and structure are a setting (`net::Shape`: worm, deep, dense or modular wiring, any number of inter
//! and command neurons); `Shape::WORM` is the 19-neuron brain of all of the above, unchanged. Its Python
//! specification is labs/games-worm/ep06_brain_sizes/sizes.py; tests/replay_sizes.rs replays tests/real_sizes.json.
//!
//! The prediction world (game 4) is the predator world with a learning mechanism in `net`: a critic that predicts,
//! the surprise (what happened against what was predicted), and plastic synapses taught by the surprise. Its Python
//! specification is labs/games-worm/ep07_prediction/prediction.py; tests/replay_prediction.rs replays
//! tests/real_prediction.json, the critic's weights, prediction and surprise included.
//!
//! `game`, `net`, `evolve` are plain Rust. `api` is what JavaScript sees (wasm-bindgen); it also runs natively.

pub mod api;
pub mod evolve;
pub mod game;
pub mod needs;
pub mod net;
pub mod rng;

pub use api::{Brain, Evolution, Life};
