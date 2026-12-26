//! Evolution: the same seed gives the same run, the wiring and the brain kind are respected, and what a
//! generation reports is what the app sees when it replays the best snake's training games in a `Life`.

use aether_lab_engine::evolve::{self, Settings, LEAK_PREDATOR};
use aether_lab_engine::net::{round_even, COMMAND, H, INTER, MOTOR};
use aether_lab_engine::{Evolution, Life};

fn small(seed: u32, plastic: bool, capacitor: bool) -> Settings {
    Settings { population: 24, kept: 4, games: 2, move_cap: 500, ..Settings::predator(seed, plastic, capacitor) }
}

#[test]
fn round_matches_torch_round_halves_go_to_the_even_number() {
    let got: Vec<f64> = [0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 0.49, 0.51, -0.51, 1.2, -1.7].iter().map(|&v| round_even(v) + 0.0).collect();
    assert_eq!(got, [0.0, 2.0, 2.0, 0.0, -2.0, -2.0, 0.0, 1.0, -1.0, 1.0, -2.0]);
}

#[test]
fn the_same_seed_gives_the_same_run_and_another_seed_another() {
    for (plastic, capacitor) in [(true, true), (true, false), (false, true), (false, false)] {
        let run = |seed| {
            let mut e = evolve::Evolution::new(small(seed, plastic, capacitor));
            let reports: Vec<_> = (0..4).map(|_| e.step()).collect();
            (reports, e.pop.clone(), e.champion(4, 600, 555_557))
        };
        let (a, b, c) = (run(3), run(3), run(4));
        assert_eq!(a.0, b.0, "reports");
        assert_eq!(a.1, b.1, "every snake of the population");
        assert_eq!(a.2, b.2, "champion");
        assert_ne!(a.1, c.1, "another seed is another run");
        assert_eq!(a.0.last().unwrap().generation, 4);
        assert!(a.0.iter().all(|r| r.best >= r.average && r.best_yet >= r.best && r.moves > 0));
    }
}

#[test]
fn every_snake_keeps_the_worm_wiring_and_its_brain_kind() {
    for (plastic, capacitor) in [(true, true), (false, false)] {
        let mut e = evolve::Evolution::new(small(1, plastic, capacitor));
        for _ in 0..3 {
            e.step();
        }
        for genes in &e.pop {
            let g = genes.genome(&e.s);
            g.check().unwrap();
            for i in 0..H {
                for s in 0..17 {
                    assert!(i < INTER || g.win[i * 17 + s] == 0, "only inter neurons read the senses");
                }
                for k in 0..H {
                    let may = ((INTER..INTER + COMMAND).contains(&i) && k < INTER + COMMAND) || (i == MOTOR && (INTER..MOTOR).contains(&k));
                    assert!(may || g.wrec[i * H + k] == 0, "wire {k} -> {i} is outside the worm wiring");
                }
                assert!((0.05..=20.0).contains(&g.thr[i]));
                assert!(if capacitor { LEAK_PREDATOR.contains(&g.leak[i]) } else { g.leak[i] == LEAK_PREDATOR[0] });
            }
            assert_eq!(plastic, g.rate > 0.0);
            assert!(plastic || g.plastic.iter().all(|&p| p == 0));
        }
    }
}

#[test]
fn a_generations_best_is_what_the_app_replays_in_a_life() {
    // through the JavaScript-facing objects, both games
    for game in [0, 1] {
        let (games, cap) = (3, 400);
        let mut evo = Evolution::new(game, 24, 4, games, cap, 11, true, true);
        let mut out = vec![];
        for _ in 0..3 {
            out = evo.step_generation();
        }
        assert_eq!(evo.generation(), 3);
        let brain = evo.best_brain();
        let (mut total, mut moves) = (0.0, 0);
        for k in 0..games {
            let mut life = Life::new(&brain, evo.game_seed(2, k));
            let mut health_top: f64 = 0.0;
            for _ in 0..cap {
                if !life.step() {
                    break;
                }
                health_top = health_top.max(life.health());
                assert!(life.head() < 4096 && life.body()[0] as u32 == life.head() && life.body().len() as u32 <= life.length());
                assert_eq!(life.outputs().len(), 19);
            }
            assert!(game == 1 || health_top <= 110.0);
            total += if game == 0 { life.life() as f64 } else { life.eaten()[0] as f64 };
            moves += life.moves();
        }
        assert_eq!(out[0], total / games as f64, "game {game}: best = the best snake's mean over its training games");
        assert!(moves > 0 && out[2] >= out[0] && out[0] >= out[1]);
    }
}

#[test]
fn a_fixed_brain_never_changes_a_weight_and_a_plastic_one_can() {
    let mut changed = [0, 0];
    for (i, plastic) in [false, true].into_iter().enumerate() {
        let mut evo = Evolution::new(0, 16, 4, 1, 300, 5, plastic, true);
        evo.step_generation();
        for seed in 0..6 {
            let brain = evo.best_brain();
            let mut life = Life::new(&brain, seed);
            while life.step() && life.moves() < 1500 {}
            changed[i] += life.changed();
            let born = brain.win();
            let differ = life.weights().iter().zip(&born[..12 * 17]).filter(|(a, b)| a != b).count() as u32;
            assert!(differ >= life.changed(), "every changed synapse shows in the weights");
        }
    }
    assert_eq!(changed[0], 0, "fixed");
    println!("plastic synapses changed over 6 lives: {}", changed[1]);
}

/// One small run, summed up in numbers that every part of evolution feeds: games, selection, breeding, mutation
/// (the thresholds and biases come through exp, log and cos). src/engine/engine.test.ts asserts the SAME numbers
/// from the WebAssembly build, so a seed gives the same run natively and in the browser.
#[test]
fn a_seed_gives_the_same_numbers_natively_and_in_webassembly() {
    let mut evo = Evolution::new(0, 32, 6, 2, 400, 2026, true, true);
    let mut out = vec![];
    for _ in 0..5 {
        out = evo.step_generation();
    }
    let brain = evo.champion(4, 400, 555_557);
    let fingerprint = [out[0], out[1], out[2], evo.moves_played(), brain.thr().iter().sum(), brain.bias().iter().sum(), brain.leak().iter().sum(),
                       brain.win().iter().map(|&w| w as f64).sum::<f64>() + brain.wrec().iter().map(|&w| w as f64).sum::<f64>(), brain.rate(), brain.fade()];
    println!("fingerprint: {fingerprint:?}");
    assert_eq!(fingerprint, FINGERPRINT);
}
const FINGERPRINT: [f64; 10] = [299.0, 203.015625, 299.0, 13057.0, 18.60792548254753, 0.13448246501768868, 9.765512241797307, 17.0, 0.25, 0.0];

#[test]
fn the_memory_world_evolves_with_its_memory_on_or_off() {
    for memory in [true, false] {
        let run = |seed| {
            let mut e = evolve::Evolution::new(Settings { population: 24, kept: 4, games: 2, move_cap: 500, ..Settings::memory(seed, memory, true) });
            let reports: Vec<_> = (0..3).map(|_| e.step()).collect();
            (reports, e.pop.clone(), e.champion(4, 600, 555_557))
        };
        let (a, b, c) = (run(3), run(3), run(4));
        assert_eq!((&a.0, &a.1, &a.2), (&b.0, &b.1, &b.2), "the same seed gives the same run");
        assert_ne!(a.1, c.1, "another seed is another run");
        let g = &a.2;
        g.check().unwrap();
        assert_eq!((g.senses(), g.memory_world, g.memory, g.rate), (20, true, memory, 0.0));
        assert!(g.win[12 * 20..].iter().all(|&w| w == 0), "only inter neurons read the senses");
    }
    // through the JavaScript-facing objects: what a generation reports is what a Life replays, memory included
    let (games, cap) = (3, 400);
    let mut evo = Evolution::memory_world(24, 4, games, cap, 11, true, false, true);
    assert_eq!((evo.game(), evo.memory(), Evolution::new(2, 8, 2, 1, 50, 0, false, false).memory(), Evolution::new(0, 8, 2, 1, 50, 0, false, false).game()), (2, true, true, 0));
    let mut out = vec![];
    for _ in 0..3 {
        out = evo.step_generation();
    }
    let brain = evo.best_brain();
    assert_eq!((brain.game(), brain.senses(), brain.memory()), (2, 20, true));
    let mut total = 0.0;
    for k in 0..games {
        let mut life = Life::new(&brain, evo.game_seed(2, k));
        for _ in 0..cap {
            if !life.step() {
                break;
            }
            assert!(life.senses().len() == 20 && life.loudest() < 4 && life.remembered().iter().all(|v| (-1.0..=1.0).contains(v)));
        }
        total += life.life() as f64;
    }
    assert_eq!(out[0], total / games as f64, "best = the best snake's mean over its training games");
}
