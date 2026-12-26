//! One evolution run of a memory-world brain of any size and structure, for labs/games-worm/ep06_brain_sizes: evolve
//! here, then have the REAL Python neuron score the champion (labs/games-worm/ep06_brain_sizes/sizes.py).
//!
//!     cargo run --release --example sizes -- <inter> <command> <worm|deep|dense|modular> <middle> <loops>
//!         <memory 0|1> <capacitor 0|1> <plastic 0|1> <seed> <generations> [moves budget] [population] [kept]
//!
//! middle counts only for deep (0 = as many as command neurons), loops only for modular.
//! Prints one JSON line per champion: the champion after <generations> generations ("pass": "generations"), and, when
//! a moves budget is given, the champion of the first generation by which the run has simulated that many game moves
//! ("pass": "moves"). The run goes on until both exist. Every line carries the training curve up to its generation:
//! the best snake's and the population's mean moves lived, and the game moves simulated, per generation.
use aether_lab_engine::evolve::{wires, Evolution, Settings, FADES, LEAK_PREDATOR, RATES};
use aether_lab_engine::net::{Shape, Structure};
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let n = |i: usize| -> u64 { a.get(i).map_or(0, |v| v.parse().expect("a whole number")) };
    let structure = [Structure::Worm, Structure::Deep, Structure::Dense, Structure::Modular].into_iter().find(|s| s.name() == a[2]).expect("worm, deep, dense or modular");
    let shape = Shape::new(n(0) as usize, n(1) as usize, structure, n(3) as usize, n(4) as usize);
    shape.check().unwrap();
    let (memory, capacitor, plastic, seed, gens, budget) = (n(5) == 1, n(6) == 1, n(7) == 1, n(8) as u32, n(9) as u32, n(10));
    let mut s = Settings::memory(seed, memory, capacitor).shaped(shape);
    s.plastic = plastic;
    if a.len() > 11 {
        s.population = n(11) as usize;
    }
    if a.len() > 12 {
        s.kept = n(12) as usize;
    }
    let (population, kept, games, move_cap) = (s.population, s.kept, s.games, s.move_cap);
    let mut e = Evolution::new(s);
    let (mut best, mut average, mut moves, mut total) = (vec![], vec![], vec![], 0u64);
    let t0 = Instant::now();
    let list = |v: Vec<String>| format!("[{}]", v.join(","));
    let (mut by_generations, mut by_moves) = (false, budget == 0);
    while !(by_generations && by_moves) {
        let r = e.step();
        total += r.moves;
        best.push(format!("{:.1}", r.best));
        average.push(format!("{:.1}", r.average));
        moves.push(r.moves.to_string());
        let mut passes = vec![];
        if !by_generations && e.generation == gens {
            by_generations = true;
            passes.push("generations");
        }
        if !by_moves && total >= budget {
            by_moves = true;
            passes.push("moves");
        }
        if e.generation % 100 == 0 {
            eprintln!("{} {}/{} seed {seed}: generation {}, best {:.0}, average {:.0}, {:.1} million moves, {:.0} s", structure.name(), shape.inter, shape.command, e.generation, r.best, r.average, total as f64 / 1e6, t0.elapsed().as_secs_f64());
        }
        for pass in passes {
            let g = e.champion(64, 3000, 555_557);
            let tau: Vec<String> = g.leak.iter().map(|l| LEAK_PREDATOR.iter().position(|x| x == l).unwrap().to_string()).collect();
            println!(
                "{{\"world\":\"memory\",\"pass\":\"{pass}\",\"inter\":{},\"command\":{},\"motor\":{},\"structure\":\"{}\",\"middle\":{},\"loops\":{},\"neurons\":{},\"wires\":{},\"learning\":\"{}\",\"body\":\"{}\",\"seed\":{seed},\"generations\":{},\"moves_total\":{total},\"moves_budget\":{budget},\"seconds\":{:.1},\"population\":{population},\"kept\":{kept},\"games\":{games},\"move_cap\":{move_cap},\"history\":{},\"average\":{},\"moves\":{},\"win\":{},\"wrec\":{},\"thr\":{},\"bias\":{},\"tau\":{},\"plastic\":{},\"rate\":{},\"fade\":{}}}",
                shape.inter, shape.command, shape.motor, structure.name(), shape.middle, shape.loops, shape.h(), wires(&shape, g.senses()),
                if plastic { "plastic" } else if memory { "memory" } else { "fixed" },
                if capacitor { "capacitor" } else { "instant" },
                e.generation, t0.elapsed().as_secs_f64(),
                list(best.clone()), list(average.clone()), list(moves.clone()),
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
    }
}
