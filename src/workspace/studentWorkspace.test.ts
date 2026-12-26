import fs from "node:fs";
import path from "node:path";
import { beforeEach, describe, expect, test } from "vitest";
import { deleteSavedModel, listSavedModels, replaceSavedModels, saveTrainedModel } from "../train/savedModels";
import { TrainableMLP, generateDataset2D } from "../train/trainerEngine";
import {
  exportStudentReportMarkdown,
  exportWorkspaceBundleJson,
  getStudentWorkspaceState,
  importWorkspaceBundleJson,
  initStudentWorkspace,
  markWorkspaceLessonPassed,
  resetStudentWorkspaceForTests,
  updateStudentProfile,
} from "./studentWorkspace";

function createMemoryStorage(): Storage {
  const map = new Map<string, string>();
  return {
    get length() {
      return map.size;
    },
    clear() {
      map.clear();
    },
    getItem(key: string) {
      return map.has(key) ? map.get(key)! : null;
    },
    key(index: number) {
      return Array.from(map.keys())[index] ?? null;
    },
    removeItem(key: string) {
      map.delete(key);
    },
    setItem(key: string, value: string) {
      map.set(key, String(value));
    },
  };
}

describe("Student Workspace store, bundle portability, grading report, and starter models", () => {
  beforeEach(() => {
    Object.defineProperty(globalThis, "localStorage", {
      value: createMemoryStorage(),
      configurable: true,
      writable: true,
    });
    replaceSavedModels([], { notify: false });
    resetStudentWorkspaceForTests();
  });

  test("falls back cleanly to browser localStorage when /workspace-api/info is 404 (static/hosted mode)", async () => {
    const staticFetch = (async () => new Response("Not Found", { status: 404 })) as unknown as typeof fetch;
    const ws = await initStudentWorkspace({ fetchImpl: staticFetch, force: true });
    expect(ws.backendMode).toBe("browser-storage");
    expect(ws.workspacePath).toBeNull();
    expect(ws.syncError).toBeNull();

    updateStudentProfile({
      studentName: "Katherine Johnson",
      schoolOrClass: "Honors AI · Period 2",
      notes: "Verified capacitor resonator holds timing across silent gaps.",
    });
    markWorkspaceLessonPassed("nn-1");
    markWorkspaceLessonPassed("perceptron-1");

    const storedPassed = JSON.parse(localStorage.getItem("aether-lab.passed.v1") ?? "{}");
    expect(storedPassed["nn-1"]).toBe(true);
    expect(storedPassed["perceptron-1"]).toBe(true);

    // Reloading from localStorage preserves profile and passed lessons
    resetStudentWorkspaceForTests();
    const reloaded = getStudentWorkspaceState();
    expect(reloaded.profile.studentName).toBe("Katherine Johnson");
    expect(reloaded.profile.schoolOrClass).toBe("Honors AI · Period 2");
    expect(reloaded.passedLessons).toEqual(["nn-1", "perceptron-1"]);
  });

  test("auto-syncs Live Trainer saveTrainedModel & deleteSavedModel calls to /workspace-api/workspace", async () => {
    const postBodies: Record<string, unknown>[] = [];
    const diskSeedModel = new TrainableMLP([2, 4, 1], 3).exportJSON(
      "Disk Seed Net",
      { lr: 0.05, rule: "adam", regime: "bitnet-b158", activation: "tanh" },
      0.94,
      0.08,
    );

    const mockLoopbackFetch = (async (url: string, init?: RequestInit) => {
      if (url === "workspace-api/info") {
        return new Response(
          JSON.stringify({
            enabled: true,
            workspacePath: "/Users/student/Documents/Aether Lab Workspace",
            mode: "documents-folder",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "workspace-api/workspace" && (!init?.method || init.method === "GET")) {
        return new Response(
          JSON.stringify({
            format: "aether-student-workspace-v1",
            profile: { studentName: "Alan Turing", schoolOrClass: "Bletchley Cohort", notes: "Initial disk note" },
            passedLessons: ["nn-2"],
            savedModels: [
              { id: "m-disk-seed", savedAt: 1732400000000, task: "2d-studio", dataset: "xor", data: diskSeedModel },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "workspace-api/workspace" && init?.method === "POST") {
        const parsed = JSON.parse(String(init.body));
        postBodies.push(parsed);
        return new Response(JSON.stringify({ ok: true }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response("Not Found", { status: 404 });
    }) as unknown as typeof fetch;

    const hydrated = await initStudentWorkspace({ fetchImpl: mockLoopbackFetch, force: true });
    expect(hydrated.backendMode).toBe("documents-folder");
    expect(hydrated.workspacePath).toBe("/Users/student/Documents/Aether Lab Workspace");
    expect(hydrated.profile.studentName).toBe("Alan Turing");
    expect(hydrated.passedLessons).toContain("nn-2");
    expect(listSavedModels().some(m => m.id === "m-disk-seed")).toBe(true);

    const beforePosts = postBodies.length;

    // Saving a trained model in Live Trainer automatically syncs to ~/Documents/Aether Lab Workspace!
    const liveNet = new TrainableMLP([2, 6, 1], 11).exportJSON(
      "Live Spiral Net",
      { lr: 0.05, rule: "adam", regime: "float32", activation: "tanh" },
      0.97,
      0.05,
    );
    const savedRec = saveTrainedModel(liveNet, "2d-studio", "spiral");
    await new Promise(r => setTimeout(r, 10));

    expect(postBodies.length).toBeGreaterThan(beforePosts);
    const latestPost = postBodies[postBodies.length - 1] as { savedModels: { id: string }[] };
    expect(latestPost.savedModels.some(m => m.id === savedRec.id)).toBe(true);
    expect(latestPost.savedModels.some(m => m.id === "m-disk-seed")).toBe(true);

    // Deleting a model also syncs automatically
    deleteSavedModel(savedRec.id);
    await new Promise(r => setTimeout(r, 10));
    const afterDeletePost = postBodies[postBodies.length - 1] as { savedModels: { id: string }[] };
    expect(afterDeletePost.savedModels.some(m => m.id === savedRec.id)).toBe(false);
  });

  test("exports and imports .aether-workspace.json bundles and generates Teacher Grading Reports (.md)", () => {
    updateStudentProfile({
      studentName: "Grace Hopper",
      schoolOrClass: "Intro to Neural Engineering · Sec A",
      notes: "2-layer BitNet solved XOR at 100% accuracy using ternary {-1, 0, +1} weights.",
    });
    markWorkspaceLessonPassed("nn-1");
    markWorkspaceLessonPassed("nn-3");
    markWorkspaceLessonPassed("nn-4");

    const net = new TrainableMLP([2, 8, 1], 9);
    const exportedNet = net.exportJSON(
      "Grace XOR BitNet",
      { lr: 0.06, rule: "adam", regime: "bitnet-b158", activation: "tanh" },
      0.99,
      0.021,
    );
    const rec = saveTrainedModel(exportedNet, "2d-studio", "xor");

    const bundleJson = exportWorkspaceBundleJson();
    const parsedBundle = JSON.parse(bundleJson);
    expect(parsedBundle.format).toBe("aether-student-workspace-v1");
    expect(parsedBundle.savedModels.length).toBe(1);

    // Generate Teacher Grading Report Markdown using course catalog summary
    const reportMd = exportStudentReportMarkdown([
      {
        id: "nn",
        label: "Neural Networks",
        lessons: [
          { id: "nn-1", label: "1 · One neuron" },
          { id: "nn-2", label: "2 · Move the line" },
          { id: "nn-3", label: "3 · Bend the line" },
          { id: "nn-4", label: "4 · Watch learn" },
        ],
      },
      {
        id: "perceptron",
        label: "Perceptron",
        lessons: [{ id: "perceptron-1", label: "1 · Resonator" }],
      },
    ]);
    expect(reportMd).toContain("Grace Hopper");
    expect(reportMd).toContain("Intro to Neural Engineering · Sec A");
    expect(reportMd).toContain("| Neural Networks | 3 / 4 | 75% | In Progress |");
    expect(reportMd).toContain("Grace XOR BitNet");
    expect(reportMd).toContain("`2 → 8 → 1`");
    expect(reportMd).toContain("**99.0%**");
    expect(reportMd).toContain("ternary {-1, 0, +1}");

    // Wipe storage as if moving to a new shared school computer, then import bundle
    Object.defineProperty(globalThis, "localStorage", {
      value: createMemoryStorage(),
      configurable: true,
      writable: true,
    });
    replaceSavedModels([], { notify: false });
    resetStudentWorkspaceForTests();
    expect(getStudentWorkspaceState().profile.studentName).toBe("");
    expect(listSavedModels().length).toBe(0);

    const restored = importWorkspaceBundleJson(bundleJson);
    expect(restored.profile.studentName).toBe("Grace Hopper");
    expect(restored.passedLessons).toEqual(["nn-1", "nn-3", "nn-4"]);
    expect(listSavedModels().length).toBe(1);
    expect(listSavedModels()[0].id).toBe(rec.id);
    expect(listSavedModels()[0].data.name).toBe("Grace XOR BitNet");

    // Rejects invalid formats cleanly
    expect(() => importWorkspaceBundleJson("{not json")).toThrow();
    expect(() => importWorkspaceBundleJson(JSON.stringify({ format: "unknown-v9" }))).toThrow();
  });

  test("validates and restores both shipped starter .aethernet.json models in student-workspace/models/", () => {
    const modelsDir = path.resolve(process.cwd(), "student-workspace", "models");
    const files = fs.readdirSync(modelsDir).filter(f => f.endsWith(".aethernet.json"));
    expect(files.length).toBeGreaterThanOrEqual(2);

    for (const file of files) {
      const raw = fs.readFileSync(path.join(modelsDir, file), "utf8");
      const imported = importWorkspaceBundleJson(raw);
      expect(imported.savedModels.length).toBe(1);
      const netData = imported.savedModels[0].data;
      expect(netData.format).toBe("aether-lab-json-v1");
      const mlp = TrainableMLP.fromJSON(netData);
      expect(mlp.sizes).toEqual(netData.sizes);
    }

    // Verify starter XOR BitNet actually achieves >95% accuracy on XOR
    const xorRaw = JSON.parse(fs.readFileSync(path.join(modelsDir, "starter-xor-bitnet.aethernet.json"), "utf8"));
    const xorMlp = TrainableMLP.fromJSON(xorRaw);
    const xorPts = generateDataset2D("xor", 96, 17, 0.03);
    const xorEval = xorMlp.evaluate(
      xorPts.map(p => [p.x, p.y]),
      xorPts.map(p => p.label),
      xorRaw.activation,
      "float32",
    );
    expect(xorEval.accuracy).toBeGreaterThanOrEqual(0.95);
  });
});
