//! Brains of other sizes and structures against the REAL Python neuron. tests/real_sizes.json (made by
//! tests/record_sizes.py): lives in the memory world played by the real neuron through
//! labs/games-worm/ep06_brain_sizes/sizes.py, by brains of all four structures (worm, deep, dense, modular) and of
//! sizes from 19 to 145 neurons, with the memory on and off, fixed and plastic synapses, leaky and no-leak neurons.
//! Compared: every turn; at checkpoints the 20 senses, health, the 4 remembered values, the loudest tone and what the
//! plastic synapses learned; the remembered values after EVERY move; the end of the game; and which neuron may read
//! which (Python's `masks` against the engine's `Shape`).

use aether_lab_engine::evolve::{self, Settings, LEAK_PREDATOR};
use aether_lab_engine::net::{Shape, Structure};
use aether_lab_engine::{Brain, Evolution, Life};
use serde_json::Value;
use std::collections::BTreeSet;

fn doc(name: &str) -> Value {
    let path = format!("{}/tests/{name}", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}
fn f(v: &Value) -> f64 {
    v.as_f64().unwrap()
}
fn n(v: &Value) -> u32 {
    v.as_u64().unwrap() as u32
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
fn brain_of(b: &Value) -> Brain {
    let win: Vec<i8> = grid(&b["win"]).into_iter().map(|w| w as i8).collect();
    let wrec: Vec<i8> = grid(&b["wrec"]).into_iter().map(|w| w as i8).collect();
    let plastic: Vec<u8> = grid(&b["plastic"]).into_iter().map(|w| w as u8).collect();
    let rate = if b["learning"].as_str().unwrap() == "plastic" { f(&b["rate"]) } else { 0.0 };
    Brain::shaped(2, b["memory"].as_bool().unwrap(), n(&b["inter"]), n(&b["command"]), n(&b["structureNumber"]), n(&b["middle"]), n(&b["loops"]), &win, &wrec,
                  &floats(&b["thr"]), &floats(&b["bias"]), &floats(&b["leak"]), &plastic, rate, f(&b["fade"]), n(&b["ticks"]))
        .ok()
        .unwrap()
}
fn life_of(brain: &Brain, r: &Value) -> Life {
    let colour: Vec<u8> = ints(&r["colour"]).into_iter().map(|c| c as u8).collect();
    Life::from_deal(brain, &cells(&r["seq"]), &cells(&r["bseq"]), n(&r["startDir"]), &colour, n(&r["hunter"])).ok().unwrap()
}

/// Play the recording's game and compare everything recorded. -> (checkpoints, memory writes, most synapses changed)
fn replay(name: &str, life: &mut Life, r: &Value, neurons: usize) -> (usize, usize, i64) {
    let turns = ints(&r["turns"]);
    let checks = r["checks"].as_array().unwrap();
    let writes = r["writes"].as_array().unwrap();
    let (mut played, mut checked, mut written, mut expect, mut changed) = (vec![], 0, 0, [0.0f64; 4], 0);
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
            let learned = life.learned();
            close(learned[0], f(&c["learned"]), 1e-9, &format!("{name}: learned amounts added up at move {move_}"));
            close(learned[1], f(&c["learnedAbs"]), 1e-9, &format!("{name}: sizes of learned amounts at move {move_}"));
            assert_eq!(life.changed() as i64, c["changed"].as_i64().unwrap(), "{name}: synapses changed at move {move_}");
            changed = changed.max(life.changed() as i64);
            checked += 1;
        }
    };
    while life.alive() && played.len() < turns.len() {
        let m = played.len();
        check(life, m);
        life.step();
        played.push(life.turn() as i64);
        assert_eq!(played[m], turns[m], "{name}: turn of move {m}");
        for w in writes.iter().filter(|w| w[0].as_u64().unwrap() as usize == m) {
            expect[w[1].as_u64().unwrap() as usize] = f(&w[2]);
            written += 1;
        }
        assert_eq!(life.remembered(), expect, "{name}: remembered values after move {m}");
        assert!(life.outputs().len() == neurons && life.charges().len() == neurons && life.outputs().iter().all(|z| [-1.0, 0.0, 1.0].contains(z)));
    }
    check(life, played.len());
    assert_eq!(played, turns, "{name}: every turn");
    assert_eq!(checked, checks.len(), "{name}: every checkpoint was compared");
    assert_eq!(written, writes.len(), "{name}: every write to the memory was compared");
    assert_eq!(life.remembered(), floats(&r["memory"]), "{name}: remembered values at the end");
    assert_eq!(life.alive(), r["alive"].as_bool().unwrap(), "{name}: alive");
    assert_eq!(life.life() as i64, r["life"].as_i64().unwrap(), "{name}: moves lived");
    close(life.health(), f(&r["health"]), 1e-12, "final health");
    assert_eq!(life.eaten().iter().map(|&n| n as i64).collect::<Vec<_>>(), ints(&r["count"]), "{name}: food / bonus / poison eaten");
    let mut hurts = grid(&r["hurt"]);
    hurts.extend(ints(&r["lived"]));
    assert_eq!(life.hurts().iter().map(|&n| n as i64).collect::<Vec<_>>(), hurts, "{name}: bites, bumps and moves alive per window");
    assert_eq!(life.length() as i64, r["length"].as_i64().unwrap(), "{name}: length");
    (checked, written, changed)
}

#[test]
fn brains_of_every_structure_and_size_replay_the_real_neurons_lives() {
    let doc = doc("real_sizes.json");
    let brains = doc["brains"].as_array().unwrap();
    let (mut structures, mut sizes, mut kinds) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    let (mut per_structure, mut written, mut changed, mut events, mut lives) = (std::collections::BTreeMap::new(), 0, 0, [0i64; 5], 0);
    for b in brains {
        let name = b["name"].as_str().unwrap();
        for (l, tau) in floats(&b["leak"]).iter().zip(floats(&b["tau"])) {
            let i = [0.05, 1.0, 4.0, 16.0, 64.0, 256.0].iter().position(|&t| t == tau).unwrap();
            assert_eq!(*l, LEAK_PREDATOR[i], "{name}: leak of tau {tau}");
        }
        let brain = brain_of(b);
        let neurons = n(&b["neurons"]);
        // the shape the engine built is the shape Python recorded
        assert_eq!((brain.game(), brain.senses(), brain.memory()), (2, 20, b["memory"].as_bool().unwrap()), "{name}");
        assert_eq!((brain.neurons(), brain.inter(), brain.middle(), brain.command(), brain.loops(), brain.structure()),
                   (neurons, n(&b["inter"]), n(&b["middle"]), n(&b["command"]), n(&b["loops"]), n(&b["structureNumber"])), "{name}: shape");
        assert_eq!(brain.neurons(), brain.inter() + brain.middle() + brain.command() + 1, "{name}: 1 motor neuron, the last");
        // which neuron may read which: Python's masks() against the engine's Shape
        let may = grid(&b["mayRead"]);
        let sense = ints(&b["maySense"]);
        let mut allowed = 0;
        for to in 0..neurons {
            assert_eq!(brain.may_sense(to), sense[to as usize] == 1, "{name}: may neuron {to} read the senses");
            allowed += 20 * sense[to as usize] as u32;
            for from in 0..neurons {
                assert_eq!(brain.may_read(to, from), may[(to * neurons + from) as usize] == 1, "{name}: may neuron {to} read neuron {from}");
                allowed += may[(to * neurons + from) as usize] as u32;
            }
        }
        assert_eq!(brain.wires_allowed(), allowed, "{name}: wires the structure allows");
        structures.insert(b["structure"].as_str().unwrap().to_string());
        sizes.insert(neurons);
        per_structure.entry(b["structure"].as_str().unwrap().to_string()).or_insert_with(BTreeSet::new).insert(neurons);
        kinds.insert(format!("{} {}", b["learning"].as_str().unwrap(), b["body"].as_str().unwrap()));
        for l in b["lives"].as_array().unwrap() {
            let r = &l["reference"];
            let name = format!("{name}, game seed {}", l["gameSeed"]);
            let mut life = life_of(&brain, r);
            assert_eq!(life.weights().len() as u32, brain.inter() * 20);
            let (checked, writes, most) = replay(&name, &mut life, r, neurons as usize);
            if !brain.memory() {
                assert_eq!(writes, 0, "{name}: a snake with its memory off never writes");
            }
            written += writes;
            changed += most;
            lives += 1;
            for (k, c) in ints(&r["count"]).into_iter().enumerate() {
                events[k] += c;
            }
            for row in r["hurt"].as_array().unwrap() {
                events[3] += ints(row)[0];
                events[4] += ints(row)[1];
            }
            println!("{name}: {} turns, {checked} checkpoints and {writes} memory writes equal the real neuron's", ints(&r["turns"]).len());
        }
    }
    println!("{lives} lives of {} brains; structures and their sizes in neurons: {per_structure:?}", brains.len());
    assert_eq!(structures.len(), 4, "worm, deep, dense and modular: {structures:?}");
    assert!(sizes.len() >= 3, "at least three sizes: {sizes:?}");
    assert!(per_structure["worm"].len() >= 3, "the worm structure at three sizes or more: {per_structure:?}");
    assert!(sizes.iter().any(|&h| h <= 64) && sizes.iter().any(|&h| h > 64 && h <= 128) && sizes.iter().any(|&h| h > 128), "brains of one, two and three words of output bits: {sizes:?}");
    assert!(kinds.iter().any(|k| k.starts_with("memory")) && kinds.iter().any(|k| k.starts_with("fixed")) && kinds.iter().any(|k| k.starts_with("plastic")), "{kinds:?}");
    assert!(kinds.iter().any(|k| k.ends_with("capacitor")) && kinds.iter().any(|k| k.ends_with("instant")), "{kinds:?}");
    assert!(written > 0 && changed > 0, "the memory was written to ({written}) and plastic synapses changed ({changed})");
    assert!(events.iter().all(|&e| e > 0), "food, bonus, poison, bites and bumps all happen in these lives: {events:?}");
}

#[test]
fn the_worm_shape_is_the_19_neuron_brain_bit_for_bit() {
    // the memory-world recordings made before shapes existed, through the shaped constructor
    let doc = doc("real_memory.json");
    for b in doc["brains"].as_array().unwrap() {
        let win: Vec<i8> = grid(&b["win"]).into_iter().map(|w| w as i8).collect();
        let wrec: Vec<i8> = grid(&b["wrec"]).into_iter().map(|w| w as i8).collect();
        let plastic: Vec<u8> = grid(&b["plastic"]).into_iter().map(|w| w as u8).collect();
        let memory = b["memory"].as_bool().unwrap();
        let args = (floats(&b["thr"]), floats(&b["bias"]), floats(&b["leak"]), f(&b["fade"]), n(&b["ticks"]));
        let shaped = Brain::shaped(2, memory, 12, 6, 0, 0, 0, &win, &wrec, &args.0, &args.1, &args.2, &plastic, 0.0, args.3, args.4).ok().unwrap();
        let old = Brain::memory_world(&win, &wrec, &args.0, &args.1, &args.2, &plastic, 0.0, args.3, args.4, memory).ok().unwrap();
        assert_eq!((shaped.neurons(), shaped.inter(), shaped.middle(), shaped.command(), shaped.loops(), shaped.structure()), (19, 12, 0, 6, 1, 0));
        assert_eq!((old.neurons(), old.inter(), old.command(), old.structure(), old.wires_allowed()), (19, 12, 6, 0, 12 * 20 + 6 * 18 + 6));
        let r = &b["reference"];
        let (mut a, mut z) = (life_of(&shaped, r), life_of(&old, r));
        for turn in ints(&r["turns"]) {
            a.step();
            z.step();
            assert_eq!((a.turn() as i64, a.turn(), a.charges(), a.remembered()), (turn, z.turn(), z.charges(), z.remembered()));
        }
    }
    // and evolution: the worm shape is the run that `Settings::memory` always was
    let run = |s: Settings| {
        let mut e = evolve::Evolution::new(Settings { population: 24, kept: 4, games: 2, move_cap: 500, ..s });
        ((0..4).map(|_| e.step()).collect::<Vec<_>>(), e.pop.clone(), e.champion(4, 600, 555_557))
    };
    assert_eq!(Settings::memory(3, true, true).shape, Shape::WORM);
    assert_eq!(run(Settings::memory(3, true, true)), run(Settings::memory(3, true, true).shaped(Shape::new(12, 6, Structure::Worm, 0, 0))));
    let (mut a, mut z) = (Evolution::shaped(2, true, 12, 6, 0, 0, 0, 24, 4, 2, 400, 7, false, true).ok().unwrap(), Evolution::memory_world(24, 4, 2, 400, 7, true, false, true));
    for _ in 0..3 {
        assert_eq!(a.step_generation(), z.step_generation());
    }
    assert_eq!((a.neurons(), a.wires_allowed(), a.best_brain().win(), a.best_brain().thr()), (19, 354, z.best_brain().win(), z.best_brain().thr()));
}

#[test]
fn evolution_keeps_every_wire_inside_the_structure_and_a_seed_gives_the_same_run() {
    let shapes = [
        Shape::new(24, 12, Structure::Worm, 0, 0),
        Shape::new(24, 12, Structure::Deep, 0, 0),
        Shape::new(10, 8, Structure::Deep, 5, 0),
        Shape::new(24, 12, Structure::Dense, 0, 0),
        Shape::new(24, 12, Structure::Modular, 0, 3),
        Shape::new(48, 24, Structure::Modular, 0, 5),
        Shape::new(96, 48, Structure::Worm, 0, 0),
    ];
    for shape in shapes {
        shape.check().unwrap();
        let run = |seed| {
            let mut e = evolve::Evolution::new(Settings { population: 12, kept: 3, games: 2, move_cap: 300, plastic: true, ..Settings::memory(seed, false, true) }.shaped(shape));
            let reports: Vec<_> = (0..3).map(|_| e.step()).collect();
            (reports, e.pop.clone(), e.champion(2, 300, 555_557))
        };
        let (a, b, c) = (run(5), run(5), run(6));
        assert_eq!((&a.0, &a.1, &a.2), (&b.0, &b.1, &b.2), "{shape:?}: the same seed gives the same run");
        assert_ne!(a.1, c.1, "{shape:?}: another seed is another run");
        let h = shape.h();
        let mut used = 0;
        for genes in &a.1 {
            let g = genes.genome(&Settings::memory(5, false, true).shaped(shape));
            g.check().unwrap();
            assert_eq!(g.stray_wire(), None, "{shape:?}: a wire outside the structure");
            assert_eq!((g.thr.len(), g.leak.len(), g.win.len(), g.wrec.len(), g.plastic.len()), (h, h, h * 20, h * h, shape.inter * 20));
            used += g.win.iter().chain(&g.wrec).filter(|&&w| w != 0).count();
        }
        let allowed = evolve::wires(&shape, 20);
        assert!(used > allowed * a.1.len() / 2 && used < allowed * a.1.len(), "{shape:?}: about two wires in three are set");
    }
    // the structures, by what they allow (24 inter, 12 command, 20 senses)
    let wires = |s, middle, loops| evolve::wires(&Shape::new(24, 12, s, middle, loops), 20);
    assert_eq!(wires(Structure::Worm, 0, 0), 24 * 20 + 12 * 36 + 12);
    assert_eq!(wires(Structure::Deep, 0, 0), 24 * 20 + 12 * 24 + 12 * 24 + 12);
    assert_eq!(wires(Structure::Dense, 0, 0), 37 * 20 + 37 * 37);
    assert_eq!(wires(Structure::Modular, 0, 3), 24 * 20 + 12 * (24 + 4) + 12);
    let m = Shape::new(24, 12, Structure::Modular, 0, 3);
    assert!(m.reads(24, 27) && !m.reads(24, 28) && m.reads(28, 31) && !m.reads(31, 32) && m.reads(36, 24) && m.reads(36, 35) && !m.reads(36, 0) && !m.reads(0, 0));
}

#[test]
fn a_shaped_generations_best_is_what_the_app_replays_and_bad_shapes_are_refused() {
    for (structure, middle, loops) in [(0, 0, 0), (1, 6, 0), (2, 0, 0), (3, 0, 2)] {
        let (games, cap) = (2, 300);
        let mut evo = Evolution::shaped(2, true, 40, 30, structure, middle, loops, 12, 3, games, cap, 9, false, false).ok().unwrap();
        let mut out = vec![];
        for _ in 0..2 {
            out = evo.step_generation();
        }
        let brain = evo.best_brain();
        let neurons = 40 + middle + 30 + 1;
        assert_eq!((brain.neurons(), evo.neurons(), brain.structure(), brain.memory(), brain.senses()), (neurons, neurons, structure, true, 20));
        let mut total = 0.0;
        for k in 0..games {
            let mut life = Life::new(&brain, evo.game_seed(1, k));
            while life.step() && life.moves() < cap {}
            assert_eq!((life.outputs().len() as u32, life.charges().len() as u32, life.weights().len()), (neurons, neurons, 40 * 20));
            total += life.life() as f64;
        }
        assert_eq!(out[0], total / games as f64, "structure {structure}: best = the best snake's mean over its training games");
        // the brain's own numbers build the same brain again
        let again = Brain::shaped(2, true, 40, 30, structure, middle, loops, &brain.win(), &brain.wrec(), &brain.thr(), &brain.bias(), &brain.leak(), &[], 0.0, brain.fade(), 4).ok().unwrap();
        assert_eq!((again.win(), again.wrec(), again.wires_allowed()), (brain.win(), brain.wrec(), brain.wires_allowed()));
    }
    // (what `Brain.shaped` and `Evolution.shaped` refuse - src/engine/engine.test.ts asserts that they throw - is
    // decided by these two; the error object itself exists only in WebAssembly)
    assert!(Shape::new(12, 6, Structure::Worm, 0, 0).check().is_ok() && Shape::new(12, 6, Structure::Deep, 0, 0).middle == 6);
    assert!(Shape::new(0, 18, Structure::Worm, 0, 0).check().is_err(), "no inter neuron");
    assert!(Shape::new(12, 6, Structure::Modular, 0, 7).check().is_err(), "more loops than command neurons");
    assert!(Shape::new(600, 600, Structure::Worm, 0, 0).check().is_err(), "too many neurons");
    assert!(Shape { motor: 2, ..Shape::WORM }.check().is_err() && Shape { middle: 3, ..Shape::WORM }.check().is_err() && Shape { loops: 2, ..Shape::WORM }.check().is_err());
    assert_eq!((Structure::from_number(3), Structure::from_number(4)), (Some(Structure::Modular), None));
    let mut g = evolve::Evolution::new(Settings { population: 2, kept: 1, ..Settings::memory(1, true, false) }).best();
    assert_eq!((g.check(), g.stray_wire()), (Ok(()), None));
    g.win[12 * 20] = 1; // a command neuron reads a sense
    assert_eq!(g.stray_wire(), Some((12, 0, true)));
    g.win[12 * 20] = 0;
    g.wrec[18 * 19] = 1; // the motor reads an inter neuron
    assert_eq!(g.stray_wire(), Some((18, 0, false)));
    g.shape = Shape::new(12, 6, Structure::Dense, 0, 0);
    assert_eq!((g.check(), g.stray_wire()), (Ok(()), None), "a dense brain may wire anything");
    g.shape = Shape::new(13, 6, Structure::Worm, 0, 0);
    assert!(g.check().is_err(), "20 neurons need longer lists");
}
