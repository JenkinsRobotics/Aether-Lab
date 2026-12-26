//! One evolution run of a predator-world or memory-world brain, for fast experiments: evolve here, then have the REAL
//! Python neuron score the champion (labs/games-worm/ep03_snake_predator/score_engine.py for the predator world,
//! labs/games-worm/ep04_snake_memory/score_engine.py for the memory world). Prints one JSON line.
//!
//!     cargo run --release --example search -- <plastic 0|1> <capacitor 0|1> <seed> <generations> [population] [kept]
//!     cargo run --release --example search -- memory <memory 0|1> <capacitor 0|1> <seed> <generations> [population] [kept]
//!
//!     cargo run --release --example search -- needs <memory 0|1> <capacitor 0|1> <seed> <generations> [population] [kept]
//!
//! The second form is the memory world (20 senses, synapses fixed): memory 1 = memory.py's "memory" brains,
//! memory 0 = its "fixed" brains (the control: the three recall senses stay 0).
//! The third form is the needs world (23 senses, energy and water, synapses fixed), scored by
//! labs/games-worm/ep05_snake_needs/score_engine.py: memory 1 = needs.py's "memory" brains, 0 = its "fixed" brains.
//! `needs-ease` in place of `needs` is the same world with an easier selection that is NOT needs.py's: ties go by
//! (energy + water) / 2 instead of min(energy, water), so a meal alone or a drink alone already counts.
//!
//!     cargo run --release --example search -- prediction <arm 0|1|2|3> <seed> <generations> [population] [kept]
//!
//! The fourth form is the prediction world (20 senses, a critic that predicts and is surprised, no-leak neurons),
//! scored by labs/games-worm/ep07_prediction/score_engine.py. arm: 0 fixed, 1 critic, 2 critic + actor, 3 raw reward.
use aether_lab_engine::evolve::{Evolution, Settings, CRATES, FADES, GAMMAS, LEAK_PREDATOR, RATES};
use aether_lab_engine::net::Arm;

/// the prediction world's run: one JSON line, with the population's mean beside the best snake's in the history
fn prediction(a: &[u32]) {
    let (arm, seed, gens) = (Arm::from_number(a[0]).expect("arm 0-3"), a[1], a[2]);
    let mut s = Settings::prediction(seed, arm);
    if a.len() > 3 {
        s.population = a[3] as usize;
    }
    if a.len() > 4 {
        s.kept = a[4] as usize;
    }
    let (population, kept, games, move_cap) = (s.population, s.kept, s.games, s.move_cap);
    let mut e = Evolution::new(s);
    let (mut best, mut average, mut moves, t0) = (vec![], vec![], 0u64, std::time::Instant::now());
    for _ in 0..gens {
        let r = e.step();
        best.push(format!("{:.1}", r.best));
        average.push(format!("{:.1}", r.average));
        moves += r.moves;
    }
    let seconds = t0.elapsed().as_secs_f64();
    let g = e.champion(64, 3000, 555_557);
    let pr = g.prediction.unwrap();
    let list = |v: Vec<String>| format!("[{}]", v.join(","));
    let at = |values: &[f64], v: f64, on: bool| if on { values.iter().position(|&x| x == v).unwrap() as i32 } else { -1 };
    println!(
        "{{\"world\":\"prediction\",\"arm\":\"{}\",\"seed\":{},\"generations\":{},\"population\":{},\"kept\":{},\"games\":{},\"move_cap\":{},\"moves_total\":{},\"seconds\":{:.1},\"history\":{},\"average\":{},\"win\":{},\"wrec\":{},\"thr\":{},\"bias\":{},\"plastic\":{},\"rate\":{},\"fade\":{},\"crate\":{},\"gamma\":{}}}",
        arm.name(), seed, gens, population, kept, games, move_cap, moves, seconds,
        list(best), list(average),
        list(g.win.iter().map(|w| w.to_string()).collect()),
        list(g.wrec.iter().map(|w| w.to_string()).collect()),
        list(g.thr.iter().map(|w| format!("{w:?}")).collect()),
        list(g.bias.iter().map(|w| format!("{w:?}")).collect()),
        list(g.plastic.iter().map(|w| w.to_string()).collect()),
        at(&RATES, g.rate, arm.actor()), at(&FADES, g.fade, true), at(&CRATES, pr.critic_rate, arm.critic()), at(&GAMMAS, pr.gamma, arm.critic()),
    );
}

fn main() {
    let words: Vec<String> = std::env::args().skip(1).collect();
    if words.first().is_some_and(|w| w == "prediction") {
        return prediction(&words[1..].iter().map(|v| v.parse().expect("numbers only")).collect::<Vec<u32>>());
    }
    let memory_world = words.first().is_some_and(|w| w == "memory");
    let ease = words.first().is_some_and(|w| w == "needs-ease");
    let needs = ease || words.first().is_some_and(|w| w == "needs");
    let a: Vec<u32> = words[(memory_world || needs) as usize..].iter().map(|v| v.parse().expect("numbers only")).collect();
    let (first, capacitor, seed, gens) = (a[0] == 1, a[1] == 1, a[2], a[3]);
    let mut s = if needs { Settings::needs(seed, first, capacitor) } else if memory_world { Settings::memory(seed, first, capacitor) } else { Settings::predator(seed, first, capacitor) };
    s.needs_ease = ease;
    if a.len() > 4 {
        s.population = a[4] as usize;
    }
    if a.len() > 5 {
        s.kept = a[5] as usize;
    }
    let (population, kept, games, move_cap) = (s.population, s.kept, s.games, s.move_cap);
    let mut e = Evolution::new(s);
    let mut history = vec![];
    for _ in 0..gens {
        history.push(format!("{:.1}", e.step().best));
    }
    let g = e.champion(64, 3000, 555_557);
    let list = |v: Vec<String>| format!("[{}]", v.join(","));
    let tau: Vec<String> = g.leak.iter().map(|l| LEAK_PREDATOR.iter().position(|x| x == l).unwrap().to_string()).collect();
    println!(
        "{{{}\"learning\":\"{}\",\"body\":\"{}\",\"seed\":{},\"generations\":{},\"population\":{},\"kept\":{},\"games\":{},\"move_cap\":{},\"history\":{},\"win\":{},\"wrec\":{},\"thr\":{},\"bias\":{},\"tau\":{},\"plastic\":{},\"rate\":{},\"fade\":{}}}",
        if ease { "\"world\":\"needs\",\"selection\":\"ties by (energy + water) / 2\"," } else if needs { "\"world\":\"needs\",\"selection\":\"ties by min(energy, water)\"," } else if memory_world { "\"world\":\"memory\"," } else { "" },
        if memory_world || needs { if first { "memory" } else { "fixed" } } else if first { "plastic" } else { "fixed" },
        if capacitor { "capacitor" } else { "instant" },
        seed, gens, population, kept, games, move_cap,
        list(history),
        list(g.win.iter().map(|w| w.to_string()).collect()),
        list(g.wrec.iter().map(|w| w.to_string()).collect()),
        list(g.thr.iter().map(|w| format!("{w:?}")).collect()),
        list(g.bias.iter().map(|w| format!("{w:?}")).collect()),
        list(tau),
        list(g.plastic.iter().map(|w| w.to_string()).collect()),
        RATES.iter().position(|&r| r == g.rate).map_or(-1, |i| i as i32),
        FADES.iter().position(|&f| f == g.fade).unwrap(),
    );
}
