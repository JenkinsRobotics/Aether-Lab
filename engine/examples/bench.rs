//! Measure evolution speed natively, through the same objects the app uses:
//!   cargo run --release --example bench -- [generations] [seed] [game 0|1] [population] [kept] [games] [move cap] [plastic 1|0] [capacitor 1|0]
//! Defaults are predator.py's run: 128 snakes x 8 games x at most 1,500 moves, plastic capacitor brains.
use aether_lab_engine::Evolution;
use std::time::Instant;

fn main() {
    let a: Vec<u32> = std::env::args().skip(1).map(|s| s.parse().expect("whole numbers")).collect();
    let arg = |i: usize, d: u32| a.get(i).copied().unwrap_or(d);
    let (gens, seed, game) = (arg(0, 10), arg(1, 0), arg(2, 0));
    let mut evo = Evolution::new(game, arg(3, 128), arg(4, 16), arg(5, 8), arg(6, 1500), seed, arg(7, 1) == 1, arg(8, 1) == 1);
    let (t0, mut moves) = (Instant::now(), 0.0);
    for _ in 0..gens {
        let t = Instant::now();
        let r = evo.step_generation();
        moves += evo.moves_played();
        println!("generation {:3}  best {:8.3}  average {:8.3}  best yet {:8.3}  moves {:8}  {:7.1} ms", evo.generation(), r[0], r[1], r[2], evo.moves_played(), t.elapsed().as_secs_f64() * 1e3);
    }
    let s = t0.elapsed().as_secs_f64();
    println!("native: {gens} generations in {s:.3} s = {:.2} generations per second, {:.2} million game moves per second", gens as f64 / s, moves / s / 1e6);
}
