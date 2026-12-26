//! The engine against the REAL Python neuron: every recording in src/worm/life.json (predator world) and the one in
//! src/worm/brain.json (first Snake) is replayed turn for turn, through the same API the app uses.
//! The recordings are made by labs/games-worm/ep03_snake_predator/export_lesson.py and
//! labs/games-worm/ep01_snake/export_brain.py.

use aether_lab_engine::evolve::{LEAK_PREDATOR, LEAK_SNAKE};
use aether_lab_engine::{Brain, Life};
use serde_json::Value;

fn load(name: &str) -> Value {
    let path = format!("{}/../src/worm/{name}", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))).unwrap()
}
fn f(v: &Value) -> f64 {
    v.as_f64().unwrap()
}
fn floats(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(f).collect()
}
fn ints(v: &Value) -> Vec<i64> {
    v.as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect()
}
fn grid(v: &Value) -> Vec<i64> {
    v.as_array().unwrap().iter().flat_map(ints).collect()
}
fn cells(v: &Value) -> Vec<u16> {
    ints(v).into_iter().map(|c| c as u16).collect()
}
fn close(a: f64, b: f64, tol: f64, what: &str) {
    assert!((a - b).abs() <= tol, "{what}: engine {a}, recording {b}");
}
/// a life in the recording's game: the same food, bonus, colours and predator
fn life_of(brain: &Brain, r: &Value) -> Life {
    let colour: Vec<u8> = ints(&r["colour"]).into_iter().map(|c| c as u8).collect();
    Life::from_deal(brain, &cells(&r["seq"]), &cells(&r["bseq"]), r["startDir"].as_u64().unwrap() as u32, &colour, r["hunter"].as_u64().unwrap() as u32)
        .ok()
        .unwrap()
}
/// the end of a predator-world game: moves lived, health, meals, bites and bumps per window, length
fn same_end(life: &Life, r: &Value) {
    assert_eq!(life.alive(), r["alive"].as_bool().unwrap(), "alive");
    assert_eq!(life.life() as i64, r["life"].as_i64().unwrap(), "moves lived");
    close(life.health(), f(&r["health"]), 1e-12, "final health");
    assert_eq!(life.eaten().iter().map(|&n| n as i64).collect::<Vec<_>>(), ints(&r["count"]), "food / bonus / poison eaten");
    let mut hurts = grid(&r["hurt"]);
    hurts.extend(ints(&r["lived"]));
    assert_eq!(life.hurts().iter().map(|&n| n as i64).collect::<Vec<_>>(), hurts, "bites, bumps and moves alive per window");
    assert_eq!(life.length() as i64, r["length"].as_i64().unwrap(), "length");
}

#[test]
fn every_brain_in_life_json_replays_the_real_neurons_life() {
    // the recordings the app ships: brains evolved in Python
    replay_all(&load("life.json"));
}

#[test]
fn brains_this_engine_evolved_replay_the_real_neurons_lives() {
    // brains of all four kinds evolved by this engine, then played by the real Python neuron (tests/record_real.py)
    let path = format!("{}/tests/real_neuron.json", env!("CARGO_MANIFEST_DIR"));
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let kinds: std::collections::BTreeSet<String> =
        doc["brains"].as_array().unwrap().iter().map(|b| format!("{} {}", b["learning"].as_str().unwrap(), b["body"].as_str().unwrap())).collect();
    assert_eq!(kinds.len(), 4, "plastic and fixed, capacitor and instant");
    replay_all(&doc);
}

fn replay_all(doc: &Value) {
    let brains = doc["brains"].as_array().unwrap();
    assert!(!brains.is_empty());
    for b in brains {
        let name = b["name"].as_str().unwrap();
        let leak = floats(&b["leak"]);
        for (l, tau) in leak.iter().zip(floats(&b["tau"])) {
            // the leaks evolution uses are the leaks the real neuron's board computed
            let i = [0.05, 1.0, 4.0, 16.0, 64.0, 256.0].iter().position(|&t| t == tau).unwrap();
            assert_eq!(*l, LEAK_PREDATOR[i], "{name}: leak of tau {tau}");
        }
        let win: Vec<i8> = grid(&b["win"]).into_iter().map(|w| w as i8).collect();
        let wrec: Vec<i8> = grid(&b["wrec"]).into_iter().map(|w| w as i8).collect();
        let plastic: Vec<u8> = grid(&b["plastic"]).into_iter().map(|w| w as u8).collect();
        let fixed = b["learning"].as_str().unwrap() != "plastic";
        let brain = Brain::new(0, &win, &wrec, &floats(&b["thr"]), &floats(&b["bias"]), &leak, &plastic, if fixed { 0.0 } else { f(&b["rate"]) },
                               f(&b["fade"]), b["ticks"].as_u64().unwrap() as u32).ok().unwrap();
        let r = &b["reference"];
        let mut life = life_of(&brain, r);
        let turns = ints(&r["turns"]);
        let checks = r["checks"].as_array().unwrap();
        let (mut played, mut checked) = (vec![], 0);
        let mut check = |life: &Life, move_: usize| {
            for c in checks.iter().filter(|c| c["move"].as_u64().unwrap() as usize == move_) {
                for (e, (x, want)) in life.senses_now().iter().zip(floats(&c["senses"])).enumerate() {
                    close(*x, want, 1e-12, &format!("{name}: sense {e} at move {move_}"));
                }
                close(life.health(), f(&c["health"]), 1e-12, &format!("{name}: health at move {move_}"));
                let learned = life.learned();
                close(learned[0], f(&c["learned"]), 1e-9, &format!("{name}: learned amounts added up at move {move_}"));
                close(learned[1], f(&c["learnedAbs"]), 1e-9, &format!("{name}: sizes of learned amounts at move {move_}"));
                assert_eq!(life.changed() as i64, c["changed"].as_i64().unwrap(), "{name}: synapses changed at move {move_}");
                checked += 1;
            }
        };
        while life.alive() && played.len() < turns.len() {
            check(&life, played.len());
            life.step();
            played.push(life.turn() as i64);
            assert_eq!(played[played.len() - 1], turns[played.len() - 1], "{name}: turn of move {}", played.len() - 1);
        }
        check(&life, played.len());
        assert_eq!(played, turns, "{name}: every turn");
        assert_eq!(checked, checks.len(), "{name}: every checkpoint was compared");
        same_end(&life, r);
        println!("{name}: {} turns and {} checkpoints equal the real neuron's", turns.len(), checked);
    }
}

#[test]
fn the_game_replays_a_python_game_steered_by_the_hand_rule() {
    // no neuron: the turns are the recording's. Meals, poison, bites and bumps, past move 500.
    let doc = load("life.json");
    let r = &doc["rulesGame"];
    use aether_lab_engine::game::{Deal, Predator};
    let deal = Deal {
        seq: cells(&r["seq"]), bseq: cells(&r["bseq"]), dir: r["startDir"].as_u64().unwrap() as u8,
        colour: core::array::from_fn(|i| ints(&r["colour"])[i] as u8), hunter: r["hunter"].as_u64().unwrap() as u16,
    };
    let mut game = Predator::new(&deal);
    let checks = r["checks"].as_array().unwrap();
    let mut checked = 0;
    for (m, turn) in ints(&r["turns"]).into_iter().enumerate() {
        for c in checks.iter().filter(|c| c["move"].as_u64().unwrap() as usize == m) {
            let mut x = [0.0; 17];
            game.senses(&mut x);
            for (e, want) in floats(&c["senses"]).into_iter().enumerate() {
                close(x[e], want, 1e-12, &format!("sense {e} at move {m}"));
            }
            close(game.health, f(&c["health"]), 1e-12, &format!("health at move {m}"));
            checked += 1;
        }
        game.step(turn as i32);
    }
    assert_eq!(checked, checks.len());
    assert!(ints(&r["count"]).iter().all(|&n| n > 0) && grid(&r["hurt"]).iter().sum::<i64>() > 0, "the recording has every kind of event");
    assert_eq!(game.alive, r["alive"].as_bool().unwrap());
    assert_eq!(game.life as i64, r["life"].as_i64().unwrap());
    close(game.health, f(&r["health"]), 1e-12, "final health");
    assert_eq!(game.count.iter().map(|&n| n as i64).collect::<Vec<_>>(), ints(&r["count"]));
    assert_eq!(game.hurt.iter().flatten().map(|&n| n as i64).collect::<Vec<_>>(), grid(&r["hurt"]));
    assert_eq!(game.lived.iter().map(|&n| n as i64).collect::<Vec<_>>(), ints(&r["lived"]));
    assert_eq!(game.length as i64, r["length"].as_i64().unwrap());
}

#[test]
fn the_first_snake_replays_the_real_neurons_game() {
    let b = load("brain.json");
    let win: Vec<i8> = grid(&b["win"]).into_iter().map(|w| w as i8).collect();
    let wrec: Vec<i8> = grid(&b["wrec"]).into_iter().map(|w| w as i8).collect();
    let leak = floats(&b["leak"]);
    assert!(leak.iter().all(|l| LEAK_SNAKE.contains(l)), "every leak is one of the leaks evolution chooses from");
    let brain = Brain::new(1, &win, &wrec, &floats(&b["thr"]), &floats(&b["bias"]), &leak, &[], 0.0, 0.0, b["ticks"].as_u64().unwrap() as u32).ok().unwrap();
    let r = &b["reference"];
    let mut life = Life::from_deal(&brain, &cells(&r["foods"]), &[], r["startDir"].as_u64().unwrap() as u32, &[], 0).ok().unwrap();
    let mut played = vec![];
    while life.alive() {
        life.step();
        played.push(life.turn() as i64);
    }
    let turns = ints(&r["turns"]);
    assert_eq!(played.len(), turns.len(), "moves played");
    assert_eq!(played, turns, "every turn");
    assert_eq!(life.eaten()[0] as i64, r["food"].as_i64().unwrap(), "food eaten");
    assert_eq!(life.life() as i64, r["moves"].as_i64().unwrap(), "moves made");
    println!("first Snake: {} turns equal the real neuron's, {} food", turns.len(), life.eaten()[0]);
}

// ------------------------------------------------------------------------------------------------ the memory world
// tests/real_memory.json (made by tests/record_memory.py): lives in labs/games-worm/ep04_snake_memory/memory.py's
// world, played by the REAL neuron. Besides the turns and the senses, the snake's 4 remembered values are compared
// after EVERY move (exactly: the recording lists every write) and the loudest tone at every checkpoint.

fn memory_doc() -> Value {
    let path = format!("{}/tests/real_memory.json", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}
fn memory_brain(b: &Value, memory: bool) -> Brain {
    let win: Vec<i8> = grid(&b["win"]).into_iter().map(|w| w as i8).collect();
    let wrec: Vec<i8> = grid(&b["wrec"]).into_iter().map(|w| w as i8).collect();
    let plastic: Vec<u8> = grid(&b["plastic"]).into_iter().map(|w| w as u8).collect();
    Brain::memory_world(&win, &wrec, &floats(&b["thr"]), &floats(&b["bias"]), &floats(&b["leak"]), &plastic, 0.0, f(&b["fade"]), b["ticks"].as_u64().unwrap() as u32, memory)
        .ok()
        .unwrap()
}
/// Play the recording's game (the brain decides, or the recording's turns steer) and compare everything recorded.
/// -> (checkpoints compared, memory writes seen)
fn replay_memory(name: &str, life: &mut Life, r: &Value, steer: bool) -> (usize, usize) {
    let turns = ints(&r["turns"]);
    let checks = r["checks"].as_array().unwrap();
    let writes = r["writes"].as_array().unwrap();
    let (mut played, mut checked, mut written, mut expect) = (vec![], 0, 0, [0.0f64; 4]);
    let mut check = |life: &Life, move_: usize| {
        for c in checks.iter().filter(|c| c["move"].as_u64().unwrap() as usize == move_) {
            let now = life.senses_now();
            assert_eq!(now.len(), 20, "{name}: the memory world has 20 senses");
            for (e, (x, want)) in now.iter().zip(floats(&c["senses"])).enumerate() {
                close(*x, want, 1e-12, &format!("{name}: sense {e} at move {move_}"));
            }
            close(life.health(), f(&c["health"]), 1e-12, &format!("{name}: health at move {move_}"));
            assert_eq!(life.remembered(), floats(&c["memory"]), "{name}: remembered values at move {move_}");
            assert_eq!(life.loudest() as i64, c["loudest"].as_i64().unwrap(), "{name}: loudest tone at move {move_}");
            checked += 1;
        }
    };
    while life.alive() && played.len() < turns.len() {
        let m = played.len();
        check(life, m);
        if steer {
            life.steer(turns[m] as i32);
        } else {
            life.step();
        }
        played.push(life.turn() as i64);
        assert_eq!(played[m], turns[m], "{name}: turn of move {m}");
        for w in writes.iter().filter(|w| w[0].as_u64().unwrap() as usize == m) {
            expect[w[1].as_u64().unwrap() as usize] = f(&w[2]);
            written += 1;
        }
        assert_eq!(life.remembered(), expect, "{name}: remembered values after move {m}");
    }
    check(life, played.len());
    assert_eq!(played, turns, "{name}: every turn");
    assert_eq!(checked, checks.len(), "{name}: every checkpoint was compared");
    assert_eq!(written, writes.len(), "{name}: every write to the memory was compared");
    assert_eq!(life.remembered(), floats(&r["memory"]), "{name}: remembered values at the end");
    same_end(life, r);
    (checked, written)
}

#[test]
fn memory_world_brains_replay_the_real_neurons_lives() {
    let doc = memory_doc();
    let brains = doc["brains"].as_array().unwrap();
    let (mut on, mut off, mut written, mut events) = (0, 0, 0, [0i64; 5]);
    for b in brains {
        let name = b["name"].as_str().unwrap();
        for (l, tau) in floats(&b["leak"]).iter().zip(floats(&b["tau"])) {
            let i = [0.05, 1.0, 4.0, 16.0, 64.0, 256.0].iter().position(|&t| t == tau).unwrap();
            assert_eq!(*l, LEAK_PREDATOR[i], "{name}: leak of tau {tau}");
        }
        let memory = b["memory"].as_bool().unwrap();
        assert_eq!(memory, b["learning"].as_str().unwrap() == "memory");
        let brain = memory_brain(b, memory);
        assert_eq!((brain.game(), brain.senses(), brain.memory()), (2, 20, memory));
        let r = &b["reference"];
        let mut life = life_of(&brain, r);
        let (checked, writes) = replay_memory(name, &mut life, r, false);
        if memory {
            on += 1;
            written += writes;
        } else {
            off += 1;
            assert_eq!(writes, 0, "{name}: a snake with its memory off never writes");
            assert!(life.remembered().iter().all(|&v| v == 0.0) && life.senses_now()[17..].iter().all(|&v| v == 0.0));
        }
        for (k, n) in ints(&r["count"]).into_iter().enumerate() {
            events[k] += n;
        }
        for row in r["hurt"].as_array().unwrap() {
            events[3] += ints(row)[0];
            events[4] += ints(row)[1];
        }
        println!("{name}: {} turns, {checked} checkpoints and {writes} memory writes equal the real neuron's", ints(&r["turns"]).len());
    }
    assert!(on > 0 && off > 0, "brains with the memory on and with it off");
    assert!(written > 0, "the memory was written to");
    assert!(events.iter().all(|&n| n > 0), "food, bonus, poison, bites and bumps all happen in these lives: {events:?}");
}

#[test]
fn the_memory_world_replays_a_python_game_steered_by_the_hand_rule() {
    // no neuron: the turns are the recording's, the memory is on. Meals, the bonus, poison, bites and bumps.
    let doc = memory_doc();
    let r = &doc["rulesGame"];
    let brain = memory_brain(&doc["brains"][0], true);
    let mut life = life_of(&brain, r);
    let (_, written) = replay_memory("rules game", &mut life, r, true);
    let values: Vec<f64> = r["writes"].as_array().unwrap().iter().map(|w| f(&w[2])).collect();
    assert!(values.iter().any(|&v| v > 0.0) && values.iter().any(|&v| v < 0.0), "good and bad things were remembered");
    assert!(ints(&r["count"]).iter().all(|&n| n > 0) && grid(&r["hurt"]).iter().sum::<i64>() > 0, "the recording has every kind of event");
    println!("rules game: {} turns and {written} memory writes equal Python's", ints(&r["turns"]).len());

    // the same game with the memory off: the same turns give the same game, and nothing is ever remembered
    let off = brain.with_memory(false);
    let mut life = life_of(&off, r);
    for turn in ints(&r["turns"]) {
        life.steer(turn as i32);
        assert!(life.remembered().iter().all(|&v| v == 0.0) && life.senses_now()[17..].iter().all(|&v| v == 0.0));
    }
    same_end(&life, r);
}

#[test]
fn the_predator_world_is_not_the_memory_world() {
    // a predator-world life has 17 senses and remembers nothing, whatever happens to it
    let doc = load("life.json");
    let b = &doc["brains"][0];
    let win: Vec<i8> = grid(&b["win"]).into_iter().map(|w| w as i8).collect();
    let wrec: Vec<i8> = grid(&b["wrec"]).into_iter().map(|w| w as i8).collect();
    let brain = Brain::new(0, &win, &wrec, &floats(&b["thr"]), &floats(&b["bias"]), &floats(&b["leak"]), &[], 0.0, 0.0, 4).ok().unwrap();
    assert_eq!((brain.game(), brain.senses(), brain.memory(), brain.with_memory(true).memory()), (0, 17, false, false));
    let r = &doc["rulesGame"];
    let mut life = life_of(&brain, r);
    for turn in ints(&r["turns"]) {
        life.steer(turn as i32);
        assert!(life.loudest() < 4);
    }
    assert_eq!((life.senses_now().len(), life.remembered()), (17, vec![0.0; 4]));
    same_end(&life, r);
}
