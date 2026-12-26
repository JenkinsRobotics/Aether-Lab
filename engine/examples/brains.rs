//! Evolve 120 generations (predator.py's settings) of each predator-world brain kind and print the champions as JSON, for
//! tests/record_real.py (which has the REAL Python neuron play them, to make tests/real_neuron.json).
//!
//!     cargo run --release --example brains            the four predator-world kinds
//!     cargo run --release --example brains memory     the memory world: memory on and off, instant and capacitor
//!                                                     (for tests/record_memory.py -> tests/real_memory.json)
use aether_lab_engine::evolve::{Evolution, Settings, FADES, LEAK_PREDATOR, RATES};

fn main() {
    let memory_world = std::env::args().nth(1).is_some_and(|w| w == "memory");
    let mut out = vec![];
    for (k, (first, capacitor)) in [(true, true), (true, false), (false, true), (false, false)].into_iter().enumerate() {
        // first: plastic synapses (predator world) or the memory on (memory world)
        let learning = if memory_world { if first { "memory" } else { "fixed" } } else if first { "plastic" } else { "fixed" };
        let mut e = Evolution::new(if memory_world { Settings::memory(200 + k as u32, first, capacitor) } else { Settings::predator(100 + k as u32, first, capacitor) });
        for _ in 0..120 {
            e.step();
        }
        let g = e.champion(16, 1500, 555_557);
        let list = |v: Vec<String>| format!("[{}]", v.join(","));
        let tau: Vec<String> = g.leak.iter().map(|l| LEAK_PREDATOR.iter().position(|x| x == l).unwrap().to_string()).collect();
        out.push(format!(
            "{{\"learning\":\"{}\",\"body\":\"{}\",\"win\":{},\"wrec\":{},\"thr\":{},\"bias\":{},\"tau\":{},\"plastic\":{},\"rate\":{},\"fade\":{}}}",
            learning,
            if capacitor { "capacitor" } else { "instant" },
            list(g.win.iter().map(|w| w.to_string()).collect()),
            list(g.wrec.iter().map(|w| w.to_string()).collect()),
            list(g.thr.iter().map(|w| format!("{w:?}")).collect()),
            list(g.bias.iter().map(|w| format!("{w:?}")).collect()),
            list(tau),
            list(g.plastic.iter().map(|w| w.to_string()).collect()),
            RATES.iter().position(|&r| r == g.rate).map_or(-1, |i| i as i32),
            FADES.iter().position(|&f| f == g.fade).unwrap(),
        ));
        eprintln!("{learning} {}: best of the last generation lived {:.0} moves", if capacitor { "capacitor" } else { "instant" }, e.last.best);
    }
    println!("[{}]", out.join(",\n"));
}
