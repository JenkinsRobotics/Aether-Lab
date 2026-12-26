import { serve, type Request } from "./evolve";

// The evolution, off the page's own thread so the page stays smooth while a generation plays.
const handle = serve(reply => self.postMessage(reply));
self.onmessage = (e: MessageEvent<Request>) => handle(e.data);
