import {
  useAlexNetCnnLesson,
  useAudioSttTtsLesson,
  useDiffusionStudioLesson,
  useJepaWorldModelLesson,
  useRnnGruTunnelLesson,
  useTransformerChatLesson,
  useVaeVsBellsLesson,
} from "../../src/classic-ai/ClassicAiLessons";
import type { CourseModule } from "../types";

export const CLASSIC_MODERN_AI_COURSE: CourseModule = {
  id: "industry",
  number: 2,
  folder: "courses/02-classic-and-modern-ai",
  label: "2 · Classic & Modern AI",
  icon: "image",
  summary: "Hands-on simulators for CNNs/AlexNet/ResNet, RNN/GRU sequence memory, Transformers & Chatbots, Diffusion image generation, VAEs, JEPA world models, and Audio STT/TTS.",
  lessons: [
    { id: "ind-1", label: "1 · CNNs: LeNet to AlexNet & ResNet skips", videoHook: "Shift a sprite 3px: watch a flat MLP go blind while 3×3 conv + ResNet skips lock on.", interactiveType: "Shifting Sprite & Conv Filter Pad" },
    { id: "ind-2", label: "2 · Sequences: RNN vs. LSTM/GRU vs. latches", videoHook: "Send a colour cue down a 24-step dark tunnel and measure fading memory.", interactiveType: "24-Step Corridor Signal Relay Game" },
    { id: "ind-3", label: "3 · Transformers, RoPE attention & mini-chatbot", videoHook: "Chat live, inspect Q·K spotlights, and watch Softmax KV-RAM vs. Sliding ReLU².", interactiveType: "Interactive Chatbot & Attention Sandbox" },
    { id: "ind-4", label: "4 · Image generation: live Diffusion denoiser", videoHook: "Dissolve sprites into Gaussian static and run 20 reverse score-denoising steps.", interactiveType: "16×16 Reverse-Diffusion Studio" },
    { id: "ind-5", label: "5 · Generative VAEs vs. Concept-Bell manifolds", videoHook: "Explore 2D latent bells, pixel lighting blur, and stranger rejection.", interactiveType: "2D Latent Bell Explorer" },
    { id: "ind-6", label: "6 · World models & JEPA (predicting meaning, not snow)", videoHook: "Track a rolling ball behind a wall under falling snow: Pixel Predictor vs. JEPA.", interactiveType: "Occluded Ball + Snow Physics Box" },
    { id: "ind-7", label: "7 · Audio, STT spectrograms & formant TTS", videoHook: "Synthesize audible formant speech and decode noisy spoken commands on Mel spectrograms.", interactiveType: "Mel-Spectrogram STT + WebAudio TTS Lab" },
  ],
  resolveLesson(id) {
    switch (id) {
      case "ind-1": return useAlexNetCnnLesson();
      case "ind-2": return useRnnGruTunnelLesson();
      case "ind-3": return useTransformerChatLesson();
      case "ind-4": return useDiffusionStudioLesson();
      case "ind-5": return useVaeVsBellsLesson();
      case "ind-6": return useJepaWorldModelLesson();
      case "ind-7": return useAudioSttTtsLesson();
      default: return null;
    }
  },
};
