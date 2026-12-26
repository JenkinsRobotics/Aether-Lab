import { useBioKnobsLesson } from "../../src/bio/BioKnobsLesson";
import { useBioLoopMemoryLesson } from "../../src/bio/BioLoopMemoryLesson";
import { useBioNoiseLesson } from "../../src/bio/BioNoiseLesson";
import { useBioSequenceRingLesson } from "../../src/bio/BioSequenceRingLesson";
import { useBioSyncLesson } from "../../src/bio/BioSyncLesson";
import { useEquationsLesson } from "../../src/bio/EquationsLesson";
import { useResonanceMonitorsLesson } from "../../src/bio/ResonanceMonitorsLesson";
import { useSpikeTrainingLesson } from "../../src/bio/SpikeTrainingLesson";
import { useSpikingCircuitsLesson } from "../../src/bio/SpikingCircuitsLesson";
import { useSpikingLogicLesson } from "../../src/bio/SpikingLogicLesson";
import { useSpikingPerceptronLesson } from "../../src/bio/SpikingPerceptronLesson";
import { useTwoStateLesson } from "../../src/bio/TwoStateLesson";
import type { CourseModule } from "../types";

export const BIO_SPIKING_COURSE: CourseModule = {
  id: "bio",
  number: 4,
  folder: "courses/04-bio-spiking-and-snn",
  label: "4 · Bio-Perceptron & SNNs",
  icon: "pulse",
  summary: "Explore real Hodgkin-Huxley action potentials, spiking logic, resonance, and noise — setting up the head-to-head test where static Pure UP replaced slow SNNs.",
  lessons: [
    "The spiking perceptron",
    "Logic from spikes",
    "Circuits on spikes",
    "Resonance and monitors",
    "A spiking sequence ring",
    "Training a spiking network",
    "A neuron with two resting states",
    "Spiking sync",
    "A spiking loop memory",
    "Everything again, with noise",
    "Slowing the neuron to brain speed",
    "Other neuron equations",
  ].map((t, i) => ({
    id: `bio-${i + 1}`,
    label: `${i + 1} · ${t}`,
    videoHook: t,
    interactiveType: "Live Membrane SpikeScope",
  })),
  resolveLesson(id) {
    switch (id) {
      case "bio-1": return useSpikingPerceptronLesson();
      case "bio-2": return useSpikingLogicLesson();
      case "bio-3": return useSpikingCircuitsLesson();
      case "bio-4": return useResonanceMonitorsLesson();
      case "bio-5": return useBioSequenceRingLesson();
      case "bio-6": return useSpikeTrainingLesson();
      case "bio-7": return useTwoStateLesson();
      case "bio-8": return useBioSyncLesson();
      case "bio-9": return useBioLoopMemoryLesson();
      case "bio-10": return useBioNoiseLesson();
      case "bio-11": return useBioKnobsLesson();
      case "bio-12": return useEquationsLesson();
      default: return null;
    }
  },
};
