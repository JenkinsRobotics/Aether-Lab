import { cpSync, createReadStream, existsSync, mkdirSync } from "node:fs";
import { createRequire } from "node:module";
import { homedir } from "node:os";
import { basename, join } from "node:path";
import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";

const require = createRequire(import.meta.url);
const { readWorkspaceFromDisk, writeWorkspaceToDisk } = require("./desktop/server.cjs");
const ICONS = "node_modules/@aether/assets/branding/apps";
const DEV_WORKSPACE_DIR = process.env.AETHER_STUDENT_WORKSPACE || join(homedir(), "Documents", "Aether Lab Workspace");

/** The shared header asks for product icons at /icons/<app>.png, which the Aether Studio host normally serves.
 *  Lab is standalone, so it carries them itself: served from @aether/assets in dev, copied into dist/icons on build.
 *  Also exposes /workspace-api/* in dev & preview so student networks auto-sync to ~/Documents/Aether Lab Workspace. */
const appIcons = (): Plugin => ({
  name: "aether-app-icons",
  configureServer(server) {
    server.middlewares.use("/icons", (req, res, next) => {
      const file = join(ICONS, basename((req.url ?? "").split("?")[0]));
      if (!file.endsWith(".png") || !existsSync(file)) return next();
      res.setHeader("Content-Type", "image/png");
      createReadStream(file).pipe(res);
    });
    server.middlewares.use("/workspace-api", async (req, res, next) => {
      if (req.headers["sec-fetch-site"] === "cross-site") {
        res.statusCode = 403;
        res.end("Cross-site refused.");
        return;
      }
      const sub = (req.url ?? "").split("?")[0];
      const sendJson = (code: number, obj: unknown) => {
        res.statusCode = code;
        res.setHeader("Content-Type", "application/json; charset=utf-8");
        res.end(JSON.stringify(obj));
      };
      if (sub === "/info" && req.method === "GET") {
        sendJson(200, { enabled: true, workspacePath: DEV_WORKSPACE_DIR, mode: "documents-folder" });
        return;
      }
      if (sub === "/workspace" && req.method === "GET") {
        sendJson(200, await readWorkspaceFromDisk(DEV_WORKSPACE_DIR));
        return;
      }
      if (sub === "/workspace" && req.method === "POST") {
        const chunks: Buffer[] = [];
        let sz = 0;
        req.on("data", (c: Buffer) => { sz += c.length; if (sz <= 4 * 1024 * 1024) chunks.push(c); });
        req.on("end", async () => {
          if (sz > 4 * 1024 * 1024) { res.statusCode = 413; res.end("Payload too large."); return; }
          try {
            const out = await writeWorkspaceToDisk(DEV_WORKSPACE_DIR, JSON.parse(Buffer.concat(chunks).toString("utf8")));
            sendJson(200, out);
          } catch {
            res.statusCode = 400;
            res.end("Invalid workspace payload.");
          }
        });
        return;
      }
      next();
    });
  },
  closeBundle() {
    mkdirSync("dist/icons", { recursive: true });
    for (const name of ["lab.png", "studio.png"]) if (existsSync(join(ICONS, name))) cpSync(join(ICONS, name), join("dist/icons", name));
  },
});

export default defineConfig({
  base: "./",
  plugins: [react(), appIcons()],
  server: { host: "127.0.0.1", strictPort: true, port: 5190 },
});
