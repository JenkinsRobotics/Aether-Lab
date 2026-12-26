//! The needs world (game 3) against the REAL Python neuron. tests/real_needs.json (made by tests/record_needs.py):
//! lives in labs/games-worm/ep05_snake_needs/needs.py's world played by the real neuron with the memory on and off,
//! and one game steered by its hand rule in which eating, the bonus, drinking, poison, a bite and a bump all happen.
//! Compared: every turn; at checkpoints the 23 senses, energy, water, the 5 remembered values and the loudest tone;
//! the remembered values after EVERY move (the recording lists every write); and the end of the game.

use aether_lab_engine::evolve::{self, Settings, LEAK_PREDATOR};
use aether_lab_engine::{Brain, Evolution, Life};
use serde_json::Value;

fn doc() -> Value {
    let path = format!("{}/tests/real_needs.json", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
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
fn brain_of(b: &Value, memory: bool) -> Brain {
    let win: Vec<i8> = grid(&b["win"]).into_iter().map(|w| w as i8).collect();
    let wrec: Vec<i8> = grid(&b["wrec"]).into_iter().map(|w| w as i8).collect();
    Brain::needs_world(&win, &wrec, &floats(&b["thr"]), &floats(&b["bias"]), &floats(&b["leak"]), b["ticks"].as_u64().unwrap() as u32, memory).ok().unwrap()
}
/// a life in the recording's game: the same food, bonus, colours, predator and pond
fn life_of(brain: &Brain, r: &Value) -> Life {
    let colour: Vec<u8> = ints(&r["colour"]).into_iter().map(|c| c as u8).collect();
    Life::needs_from_deal(brain, &cells(&r["seq"]), &cells(&r["bseq"]), r["startDir"].as_u64().unwrap() as u32, &colour, r["hunter"].as_u64().unwrap() as u32,
                          r["pond"].as_u64().unwrap() as u32)
        .ok()
        .unwrap()
}

/// Play the recording's game (the brain decides, or the recording's turns steer) and compare everything recorded.
/// -> (checkpoints compared, memory writes seen, drinks seen as events)
fn replay(name: &str, life: &mut Life, r: &Value, steer: bool) -> (usize, usize, i64) {
    let turns = ints(&r["turns"]);
    let checks = r["checks"].as_array().unwrap();
    let writes = r["writes"].as_array().unwrap();
    let (mut played, mut checked, mut written, mut expect, mut drank) = (vec![], 0, 0, [0.0f64; 5], 0);
    let mut check = |life: &Life, move_: usize| {
        for c in checks.iter().filter(|c| c["move"].as_u64().unwrap() as usize == move_) {
            let now = life.senses_now();
            assert_eq!(now.len(), 23, "{name}: the needs world has 23 senses");
            for (e, (x, want)) in now.iter().zip(floats(&c["senses"])).enumerate() {
                close(*x, want, 1e-12, &format!("{name}: sense {e} at move {move_}"));
            }
            close(life.energy(), f(&c["energy"]), 1e-12, &format!("{name}: energy at move {move_}"));
            close(life.water(), f(&c["water"]), 1e-12, &format!("{name}: water at move {move_}"));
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
        drank += (life.event() & 64 != 0) as i64;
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
    assert_eq!(drank, ints(&r["count"])[3], "{name}: a drink is an event");
    (checked, written, drank)
}
/// the end of a needs-world game: moves lived, both reserves, meals, drinks, bites, bumps, length
fn same_end(life: &Life, r: &Value) {
    assert_eq!(life.alive(), r["alive"].as_bool().unwrap(), "alive");
    assert_eq!(life.life() as i64, r["life"].as_i64().unwrap(), "moves lived");
    close(life.energy(), f(&r["energy"]), 1e-12, "final energy");
    close(life.water(), f(&r["water"]), 1e-12, "final water");
    close(life.health(), f(&r["energy"]).min(f(&r["water"])), 1e-12, "health = the lower reserve");
    let mut count: Vec<i64> = life.eaten().iter().map(|&n| n as i64).collect();
    count.push(life.drinks() as i64);
    assert_eq!(count, ints(&r["count"]), "food / bonus / poison eaten, drinks");
    assert_eq!(life.hurts().iter().map(|&n| n as i64).collect::<Vec<_>>(), [r["bites"].as_i64().unwrap(), r["bumps"].as_i64().unwrap()], "bites, bumps");
    assert_eq!(life.length() as i64, r["length"].as_i64().unwrap(), "length");
}

#[test]
fn needs_world_brains_replay_the_real_neurons_lives() {
    let doc = doc();
    let brains = doc["brains"].as_array().unwrap();
    let (mut on, mut off, mut written, mut events) = (0, 0, 0, [0i64; 6]);
    for b in brains {
        let name = b["name"].as_str().unwrap();
        for (l, tau) in floats(&b["leak"]).iter().zip(floats(&b["tau"])) {
            let i = [0.05, 1.0, 4.0, 16.0, 64.0, 256.0].iter().position(|&t| t == tau).unwrap();
            assert_eq!(*l, LEAK_PREDATOR[i], "{name}: leak of tau {tau}");
        }
        let memory = b["memory"].as_bool().unwrap();
        assert_eq!(memory, b["learning"].as_str().unwrap() == "memory");
        let brain = brain_of(b, memory);
        assert_eq!((brain.game(), brain.senses(), brain.memory(), brain.rate()), (3, 23, memory, 0.0));
        let r = &b["reference"];
        let mut life = life_of(&brain, r);
        assert_eq!((life.colours().len(), life.things().len(), life.things()[4] as i64), (5, 5, r["pond"].as_i64().unwrap()));
        let (checked, writes, _) = replay(name, &mut life, r, false);
        if memory {
            on += 1;
            written += writes;
        } else {
            off += 1;
            assert_eq!(writes, 0, "{name}: a snake with its memory off never writes");
            assert!(life.remembered().iter().all(|&v| v == 0.0) && life.senses_now()[20..].iter().all(|&v| v == 0.0));
        }
        for (k, n) in ints(&r["count"]).into_iter().enumerate() {
            events[k] += n;
        }
        events[4] += r["bites"].as_i64().unwrap();
        events[5] += r["bumps"].as_i64().unwrap();
        println!("{name}: {} turns, {checked} checkpoints and {writes} memory writes equal the real neuron's", ints(&r["turns"]).len());
    }
    assert!(on > 0 && off > 0, "brains with the memory on and with it off");
    assert!(written > 0, "the memory was written to");
    assert!(events.iter().all(|&n| n > 0), "food, bonus, poison, drinks, bites and bumps all happen in these lives: {events:?}");
}

#[test]
fn the_needs_world_replays_a_python_game_steered_by_the_hand_rule() {
    // no neuron: the turns are the recording's, the memory is on. Meals, the bonus, drinks, poison, a bite, a bump.
    let doc = doc();
    let r = &doc["rulesGame"];
    let brain = brain_of(&doc["brains"][0], true);
    let mut life = life_of(&brain, r);
    let (_, written, drank) = replay("rules game", &mut life, r, true);
    let values: Vec<f64> = r["writes"].as_array().unwrap().iter().map(|w| f(&w[2])).collect();
    assert!(values.iter().any(|&v| v > 0.0) && values.iter().any(|&v| v < 0.0), "good and bad things were remembered");
    assert!(ints(&r["count"]).iter().all(|&n| n > 0) && r["bites"].as_i64().unwrap() > 0 && r["bumps"].as_i64().unwrap() > 0, "the recording has every kind of event");
    println!("rules game: {} turns, {drank} drinks and {written} memory writes equal Python's", ints(&r["turns"]).len());

    // the same game with the memory off: the same turns give the same game, and nothing is ever remembered
    let off = brain.with_memory(false);
    assert_eq!((off.game(), off.memory()), (3, false));
    let mut life = life_of(&off, r);
    for turn in ints(&r["turns"]) {
        life.steer(turn as i32);
        assert!(life.remembered().iter().all(|&v| v == 0.0) && life.senses_now()[20..].iter().all(|&v| v == 0.0));
    }
    same_end(&life, r);
}

#[test]
fn the_needs_world_evolves_and_the_other_games_do_not_change() {
    for memory in [true, false] {
        let run = |seed| {
            let mut e = evolve::Evolution::new(Settings { population: 24, kept: 4, games: 2, move_cap: 500, ..Settings::needs(seed, memory, true) });
            let reports: Vec<_> = (0..3).map(|_| e.step()).collect();
            (reports, e.pop.clone(), e.champion(4, 600, 555_557))
        };
        let (a, b, c) = (run(3), run(3), run(4));
        assert_eq!((&a.0, &a.1, &a.2), (&b.0, &b.1, &b.2), "the same seed gives the same run");
        assert_ne!(a.1, c.1, "another seed is another run");
        let g = &a.2;
        g.check().unwrap();
        assert_eq!((g.senses(), g.needs, g.memory_world, g.memory, g.rate), (23, true, false, memory, 0.0));
        assert!(g.win[12 * 23..].iter().all(|&w| w == 0), "only inter neurons read the senses");
    }
    // through the JavaScript-facing objects: what a generation reports is what a Life replays
    let (games, cap) = (3, 400);
    let mut evo = Evolution::needs_world(24, 4, games, cap, 11, true, false);
    assert_eq!((evo.game(), evo.memory(), Evolution::new(3, 8, 2, 1, 50, 0, false, false).memory(), Evolution::needs_world(8, 2, 1, 50, 0, false, true).memory()), (3, true, true, false));
    let mut out = vec![];
    for _ in 0..3 {
        out = evo.step_generation();
    }
    let brain = evo.best_brain();
    assert_eq!((brain.game(), brain.senses(), brain.memory()), (3, 23, true));
    let mut total = 0.0;
    for k in 0..games {
        let mut life = Life::new(&brain, evo.game_seed(2, k));
        let pond = life.things()[4];
        for _ in 0..cap {
            if !life.step() {
                break;
            }
            assert!(life.senses().len() == 23 && life.loudest() < 5 && life.remembered().iter().all(|v| (-1.0..=1.0).contains(v)));
            assert!(life.things()[4] == pond && life.energy() <= 110.0 && life.water() <= 100.0 && life.health() == life.energy().min(life.water()));
        }
        total += life.life() as f64;
    }
    assert_eq!(out[0], total / games as f64, "best = the best snake's mean over its training games");
    // a needs-world brain cannot be put into another game's deal, nor another brain into a needs-world deal
    let other = Evolution::new(0, 8, 2, 1, 50, 0, false, false).best_brain();
    assert_eq!((other.game(), other.senses(), other.with_memory(true).memory()), (0, 17, false));
    let mut life = Life::new(&other, 3);
    life.step();
    assert!(life.water().is_nan() && life.drinks() == 0 && life.things().len() == 4 && life.colours().len() == 4);
}
