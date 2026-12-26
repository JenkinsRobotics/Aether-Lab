//! The prediction world against the REAL Python neuron: every life in tests/real_prediction.json (recorded by
//! tests/record_prediction.py through labs/games-worm/ep07_prediction/prediction.py) is replayed turn for turn
//! through the same API the app uses, with the critic's weights, its prediction p, its surprise delta and the
//! plastic synapses' learned amounts compared at every checkpoint. The ablated lives (learning off, learning
//! frozen at a move) are among them.

use aether_lab_engine::evolve::{self, Settings, CRATES, GAMMAS, LEAK_PREDATOR};
use aether_lab_engine::net::Arm;
use aether_lab_engine::{Brain, Evolution, Life};
use serde_json::Value;

fn doc() -> Value {
    let path = format!("{}/tests/real_prediction.json", env!("CARGO_MANIFEST_DIR"));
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
fn brain_of(b: &Value) -> Brain {
    let win: Vec<i8> = grid(&b["win"]).into_iter().map(|w| w as i8).collect();
    let wrec: Vec<i8> = grid(&b["wrec"]).into_iter().map(|w| w as i8).collect();
    let plastic: Vec<u8> = grid(&b["plastic"]).into_iter().map(|w| w as u8).collect();
    let leak = floats(&b["leak"]);
    assert!(leak.iter().all(|&l| l == LEAK_PREDATOR[0]), "no-leak neurons: the leak the real neuron's board computed");
    Brain::prediction_world(b["armNumber"].as_u64().unwrap() as u32, &win, &wrec, &floats(&b["thr"]), &floats(&b["bias"]), &leak, &plastic, f(&b["rate"]), f(&b["fade"]),
                            f(&b["criticRate"]), f(&b["gamma"]), b["ticks"].as_u64().unwrap() as u32).ok().unwrap()
}

#[test]
fn the_engine_replays_the_real_neurons_lives_in_the_prediction_world() {
    let doc = doc();
    let brains = doc["brains"].as_array().unwrap();
    let (mut arms, mut ablated, mut learned_w, mut changed, mut events) = ([0; 4], 0, 0, 0, [0i64; 5]);
    for b in brains {
        let name = b["name"].as_str().unwrap();
        let brain = brain_of(b);
        let arm = Arm::from_number(brain.arm()).unwrap();
        assert_eq!((brain.game(), brain.senses(), arm.name()), (4, 20, b["arm"].as_str().unwrap()), "{name}");
        arms[arm as usize] += 1;
        let r = &b["reference"];
        let colour: Vec<u8> = ints(&r["colour"]).into_iter().map(|c| c as u8).collect();
        let mut life = Life::from_deal(&brain, &cells(&r["seq"]), &cells(&r["bseq"]), r["startDir"].as_u64().unwrap() as u32, &colour, r["hunter"].as_u64().unwrap() as u32).ok().unwrap();
        if let Some(until) = r["learnUntil"].as_u64() {
            life.stop_learning_at(until as u32);
            ablated += 1;
        }
        let turns = ints(&r["turns"]);
        let checks = r["checks"].as_array().unwrap();
        let (mut played, mut checked) = (0, 0);
        loop {
            let check = checks.iter().find(|c| c["move"].as_u64().unwrap() as usize == played);
            if let Some(c) = check {
                // as things are BEFORE this move
                close(life.health(), f(&c["health"]), 1e-12, &format!("{name}: health at move {played}"));
                for (e, (w, want)) in life.critic_weights().iter().zip(floats(&c["w"])).enumerate() {
                    close(*w, want, 1e-12, &format!("{name}: critic weight {e} at move {played}"));
                }
                let learned = life.learned();
                close(learned[0], f(&c["learned"]), 1e-9, &format!("{name}: learned amounts added up at move {played}"));
                close(learned[1], f(&c["learnedAbs"]), 1e-9, &format!("{name}: sizes of learned amounts at move {played}"));
                assert_eq!(life.changed() as i64, c["changed"].as_i64().unwrap(), "{name}: synapses changed at move {played}");
                checked += 1;
            }
            if !life.alive() || played == turns.len() {
                break;
            }
            life.step();
            assert_eq!(life.turn() as i64, turns[played], "{name}: turn of move {played}");
            if let Some(c) = check {
                // what the brain read on this move, and the critic's prediction and surprise
                for (e, (x, want)) in life.senses().iter().zip(floats(&c["senses"])).enumerate() {
                    close(*x, want, 1e-12, &format!("{name}: sense {e} on move {played}"));
                }
                close(life.prediction(), f(&c["p"]), 1e-12, &format!("{name}: p on move {played}"));
                close(life.surprise(), f(&c["delta"]), 1e-12, &format!("{name}: delta on move {played}"));
                close(life.reward(), f(&c["r"]), 1e-12, &format!("{name}: r on move {played}"));
            }
            played += 1;
        }
        assert_eq!(played, turns.len(), "{name}: every turn");
        assert_eq!(checked, checks.len(), "{name}: every checkpoint was compared");
        assert_eq!(life.alive(), r["alive"].as_bool().unwrap(), "{name}: alive");
        assert_eq!(life.life() as i64, r["life"].as_i64().unwrap(), "{name}: moves lived");
        close(life.health(), f(&r["health"]), 1e-12, &format!("{name}: final health"));
        assert_eq!(life.eaten().iter().map(|&n| n as i64).collect::<Vec<_>>(), ints(&r["count"]), "{name}: food / bonus / poison eaten");
        let mut hurts = grid(&r["hurt"]);
        hurts.extend(ints(&r["lived"]));
        assert_eq!(life.hurts().iter().map(|&n| n as i64).collect::<Vec<_>>(), hurts, "{name}: bites, bumps and moves alive per window");
        assert_eq!(life.length() as i64, r["length"].as_i64().unwrap(), "{name}: length");
        let last = checks.last().unwrap();
        learned_w += floats(&last["w"]).iter().any(|&w| w != 0.0) as i32;
        changed += (last["changed"].as_i64().unwrap() > 0) as i32;
        for (k, n) in ints(&r["count"]).into_iter().chain(grid(&r["hurt"]).chunks(2).fold([0, 0], |a, c| [a[0] + c[0], a[1] + c[1]])).enumerate() {
            events[k] += n;
        }
        if r["learnUntil"].as_u64() == Some(0) {
            assert!(floats(&last["w"]).iter().all(|&w| w == 0.0) && last["changed"].as_i64() == Some(0) && f(&last["learnedAbs"]) == 0.0, "{name}: learning off: nothing was learned");
        }
        println!("{name}: {} turns and {checked} checkpoints equal the real neuron's", turns.len());
    }
    assert!(arms.iter().all(|&n| n > 0), "every arm is in the recording: {arms:?}");
    assert!(ablated > 0 && learned_w > 0 && changed > 0, "ablated lives, lives whose critic learned, lives whose synapses changed");
    assert!(events.iter().all(|&n| n > 0), "food, bonus, poison, bites and bumps all happen in these lives: {events:?}");
}

#[test]
fn the_prediction_world_evolves_and_the_other_games_do_not_change() {
    for arm in [Arm::Fixed, Arm::Critic, Arm::CriticActor, Arm::RawReward] {
        let run = |seed| {
            let mut e = evolve::Evolution::new(Settings { population: 24, kept: 4, games: 2, move_cap: 500, ..Settings::prediction(seed, arm) });
            let reports: Vec<_> = (0..3).map(|_| e.step()).collect();
            (reports, e.pop.clone(), e.champion(4, 600, 555_557))
        };
        let (a, b, c) = (run(3), run(3), run(4));
        assert_eq!((&a.0, &a.1, &a.2), (&b.0, &b.1, &b.2), "the same seed gives the same run");
        assert_ne!(a.1, c.1, "another seed is another run");
        let g = &a.2;
        g.check().unwrap();
        let pr = g.prediction.unwrap();
        assert_eq!((g.senses(), g.predator, g.memory_world, g.needs, pr.arm), (20, true, false, false, arm));
        assert!(g.win[12 * 20..].iter().all(|&w| w == 0), "only inter neurons read the senses");
        assert!(g.leak.iter().all(|&l| l == LEAK_PREDATOR[0]), "no-leak neurons");
        assert_eq!((g.rate > 0.0, g.plastic.iter().any(|&p| p > 0)), (arm.actor(), arm.actor()), "{arm:?}: synapses learn in the actor arms only");
        assert_eq!((CRATES.contains(&pr.critic_rate), GAMMAS.contains(&pr.gamma)), (arm.critic(), arm.critic()), "{arm:?}: a critic's rate and gamma in the critic arms only");
    }
    // through the JavaScript-facing objects: what a generation reports is what a Life replays
    let (games, cap) = (3, 400);
    let mut evo = Evolution::prediction_world(2, 24, 4, games, cap, 11).ok().unwrap();
    assert_eq!(evo.game(), 4);
    let mut out = vec![];
    for _ in 0..3 {
        out = evo.step_generation();
    }
    let brain = evo.best_brain();
    assert_eq!((brain.game(), brain.senses(), brain.arm()), (4, 20, 2));
    let (mut total, mut moved) = (0.0, false);
    for k in 0..games {
        let mut life = Life::new(&brain, evo.game_seed(2, k));
        for _ in 0..cap {
            if !life.step() {
                break;
            }
            let (x, p, d) = (life.senses(), life.prediction(), life.surprise());
            assert!(x.len() == 20 && life.critic_weights().len() == 17 && life.critic_weights().iter().all(|w| w.abs() <= 4.0));
            assert_eq!((x[17], x[18], x[19] + 0.0), (p.clamp(-1.0, 1.0), d.clamp(0.0, 1.0), (-d).clamp(0.0, 1.0) + 0.0), "senses 17-19 are p and the two signs of delta");
            moved |= life.critic_weights().iter().any(|&w| w != 0.0);
        }
        total += life.life() as f64;
    }
    assert!(moved, "the critic's weights moved during a life");
    assert_eq!(out[0], total / games as f64, "best = the best snake's mean over its training games");
    // the ablation: with learning off from move 0 the critic's weights stay 0, so p is 0 and delta is r
    let mut life = Life::new(&brain, 5);
    life.stop_learning_at(0);
    for _ in 0..300 {
        life.step();
        assert!(life.critic_weights().iter().all(|&w| w == 0.0) && life.changed() == 0 && life.prediction() == 0.0 && life.surprise() == life.reward());
    }
    // the other games know nothing of it
    let other = Evolution::new(0, 8, 2, 1, 50, 0, true, false).best_brain();
    assert_eq!((other.game(), other.senses(), other.arm(), other.critic_rate(), other.gamma()), (0, 17, 0, 0.0, 0.0));
    let mut life = Life::new(&other, 3);
    life.stop_learning_at(0);
    life.step();
    assert!(life.critic_weights().is_empty() && life.prediction() == 0.0 && life.surprise() == 0.0 && life.senses().len() == 17);
}
