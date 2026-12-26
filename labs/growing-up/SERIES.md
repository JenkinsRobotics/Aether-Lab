# Series: Growing Up

Planned. Nothing here is built yet.

This series comes after *Building the Omni Brain* (`../omni-build/SERIES.md`), which assembles the brain and
proves each segment with classic animal tests. One Omni Brain (`UniversalOmniBrain`, developed in `../Neural Networks Playground/Universal Networks`) learns its
skills in the order a baby does: hear and see first, then cry and coo, babble, reach, imitate, crawl, say first words,
walk, talk in turns, and finally play with sound (singing, animal noises, beatboxing). The **same brain** is carried
from episode to episode: each episode loads the brain the last one saved, adds one skill, and re-checks the skills it
already had, so forgetting shows up as a number.

## Rules for this series

- **Organs may be hand-written; skills may not.** An organ (the ear's filters, the eye's pixels, the voice box's
  physics, the inner ear's motion sense) is a fixed, universal part of the body, and its data points are listed in the
  episode. Everything the brain *does* with those organs - what to say, where to go, how to make a laugh - is learned.
  No if-rules, searches or lookup tables in the brain's decisions.
- **One brain, carried forward.** Every episode starts from the previous episode's saved brain and reports the old
  skills again after training the new one.
- **Scored from outside.** A skill is judged by something other than the brain's own senses (for the voice: measured
  sound similarity and an independent speech check, never only "its own ear thinks it matches").
- **Child-like data budget.** Each episode reports how much it heard, saw or practised to learn the skill.
- **No number is written by hand**, as in every Lab series.

## The voice box (an organ, built in versions)

The brain does not write waveforms. It plays a voice box: a hand-written physical model of a throat, driven by a few
muscle channels about 100 times a second, that turns them into a real waveform. Its own ear hears the result, exactly
as it hears other people.

| Version | Parts (muscle channels) | What it can make |
|---|---|---|
| 1. Core throat | lungs (out), vocal folds (tension, closure), larynx height, jaw, tongue body (front-back, high-low), tongue tip, lips (round, close), soft palate; hiss at narrow points, a burst on every release | vowels and consonants, crying, laughing, whisper, humming, simple kick / snare / hi-hat |
| 2. Advanced throat | adds breathing in, false vocal folds, lip trills, tongue clicks, and sources running at the same time (humming while the lips drum) | growl, rasp, inward snares, clicks: beatboxing |
| 3. Beyond a throat | extra channels for sounds no throat makes (engines, doors), added only when an episode needs them | any single sound source |

Copying a particular person or thing is one skill plus a **profile**: how to play is learned once; whose voice it is
is mostly a set of organ settings (harmonic shape, breathiness, resonances, pitch range) the brain works out by
listening.

Prior work this builds on: Jaeger Omni's Lyra research already rebuilds captured speech well from 100-per-second
controls, while its learned text-to-speech planner and speech recogniser were the weak parts. Omni V2's voice box is
Kokoro-82M (an off-the-shelf speech model) with learned emotion and non-verbal adapters. This series grows the
missing part - learning *how* to drive a voice - the way a child does, babbling before words.

## Voice training and testing themes (user, 2026-11-26)

The Playground's voice work (Emergence demo 37b onward: text -> brain -> voice box, matched to clean reference audio)
becomes this series' sound-making training once it is proven.

- **Making sound (output), tested with games.** Rhythm and singing games of our own design, in the style of band
  and karaoke games: hit notes and drum hits in time, hold a pitch, follow a melody, keep in key. Scores come from the
  game (timing error, pitch error), not from a person.
- **Hearing (input, speech to text), themed on learning an unknown language from scratch.** Like a first-contact
  story where two beings with no shared language work out each other's words from sounds plus the things they point
  at (the user's reference: Project Hail Mary). Our own made-up languages and scenes, so the brain must work words
  out from sound + context, the way a baby does; real languages after that.

## Episodes

| # | Age (roughly) | Episode | Question | Difficulty | Status |
|---|---|---|---|---|---|
| 1 | 0-3 months | Hearing | Can the ear tell sounds apart (voices, speech sounds, noises) with no labels, just by listening? | 2 of 5 | Planned |
| 2 | 0-3 months | Seeing | Can the eye follow a moving thing and pick out faces? | 2 of 5 | Planned |
| 3 | 0-3 months | Crying and cooing | Voice box version 1 arrives. Does a need (hunger, discomfort) learn to come out as a cry, and contentment as a coo? | 3 of 5 | Planned |
| 4 | 4-6 months | Babbling | Playing the voice box at random and listening, does the brain learn what its muscles will sound like before it hears them? | 3 of 5 | Planned |
| 5 | 4-6 months | Laughing | Does a joy state learn to drive the rhythmic breath bursts of a laugh? | 3 of 5 | Planned |
| 6 | 4-6 months | Reaching | Same idea as babbling, for an arm: does random movement plus watching teach it to reach what it sees? | 3 of 5 | Planned |
| 7 | 6-9 months | Copying sounds | A sound comes in; can it find the muscle moves that make the same sound come out (vowels, then syllables)? | 4 of 5 | Planned |
| 8 | 6-9 months | Things still exist | Does the brain keep track of an object after it is hidden? | 3 of 5 | Planned |
| 9 | 6-9 months | Crawling | Moving with only its senses and an inner ear, does a space-time region learn where it is and which way home is? (Emergence demo 28 is the first try.) | 4 of 5 | Planned |
| 10 | 9-12 months | First words | Does a heard word get linked to the thing it saw, and can it say the word back? | 4 of 5 | Planned |
| 11 | 9-12 months | Finding the way | Can it build its own mental map and route home on it, with a learned planner? (Emergence demo 27 is the first try.) | 4 of 5 | Planned |
| 12 | 12-18 months | Any voice | Same copying skill, new speakers: can it pick up a new person's voice profile from a few seconds of listening? | 4 of 5 | Planned |
| 13 | 12-18 months | Walking | Can it keep balance and walk, adapting when its body changes? | 5 of 5 | Planned |
| 14 | 18-24 months | Talking in turns | Can it speak and listen at the same time, stop when interrupted, and answer with two-word phrases? | 5 of 5 | Planned |
| 15 | 2-3 years | Sound play | Voice box version 2: animal noises, singing a tune, the basic beatbox kit. | 5 of 5 | Planned |
| 16 | 3+ years | Beatboxing and beyond | Sources at the same time (bass hum plus drums), then version 3 for sounds no throat can make. | 5 of 5 | Planned |

Episodes load the Omni Brain framework from `../framework/` (a checked copy of the Playground's
`universal_networks`; `python3 labs/framework/sync.py --check`) with `import framework_path`.
