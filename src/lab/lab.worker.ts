import { loadEngine } from "../engine";
import type { ToWorker } from "./labCore";
import { serve } from "./labEngine";

// One evolution run, off the page's own thread. The engine's .wasm is fetched by a relative address (see
// src/engine/index.ts), so this works from static files in any folder. Messages that arrive while it loads wait.
const handle = serve(reply => self.postMessage(reply));
const ready = loadEngine();
let chain: Promise<void> = ready;
self.onmessage = (e: MessageEvent<ToWorker>) => {
  chain = chain.then(() => handle(e.data), error => { self.postMessage({ type: "failed", message: `The engine did not load: ${error instanceof Error ? error.message : String(error)}` }); });
};
