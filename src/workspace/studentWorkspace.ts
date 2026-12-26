import { useEffect, useState } from "react";
import {
  MAX_SAVED_MODELS,
  deleteSavedModel,
  isValidSavedModelRecord,
  listSavedModels,
  replaceSavedModels,
  resetSavedModelsCache,
  saveTrainedModel,
  subscribeSavedModels,
  upsertSavedModelRecord,
  type SavedModelRecord,
  type SavedModelTask,
} from "../train/savedModels";
import type { ExportedAetherNet } from "../train/trainerEngine";

export type WorkspaceBackendMode = "documents-folder" | "browser-storage";

export type StudentProfile = {
  studentName: string;
  schoolOrClass: string;
  notes: string;
};

export type CourseProgressItem = {
  id: string;
  label: string;
  passedCount: number;
  totalCount: number;
};

export type CourseCatalogEntry = {
  id: string;
  label: string;
  icon?: string;
  lessons: readonly { id: string; label: string }[];
};

export type CourseSummaryInput = CourseProgressItem | CourseCatalogEntry;

export type StudentWorkspaceBundle = {
  format: "aether-student-workspace-v1";
  exportedAt: string;
  updatedAt: number;
  profile: StudentProfile;
  passedLessons: string[];
  savedModels: SavedModelRecord[];
};

export type StudentWorkspaceState = {
  backendMode: WorkspaceBackendMode;
  workspacePath: string | null;
  syncing: boolean;
  lastSyncedAt: number | null;
  syncError: string | null;
  profile: StudentProfile;
  passedLessons: string[];
  savedModels: SavedModelRecord[];
  updatedAt: number;
};

const WORKSPACE_STORAGE_KEY = "aether-lab.studentWorkspace.v1";
const PASSED_STORAGE_KEY = "aether-lab.passed.v1";
const SAFE_ID_RE = /^[a-zA-Z0-9_-]{1,64}$/;
const VALID_TASKS = new Set<SavedModelTask>(["2d-studio", "classify", "segment", "maze"]);

type WorkspaceListener = () => void;
const listeners = new Set<WorkspaceListener>();

let activeFetch: typeof fetch | null = typeof fetch === "function" ? fetch.bind(globalThis) : null;
let hydratingModels = false;
let initializedOnce = false;
let latestCoursesSummary: CourseProgressItem[] | null = null;

function sanitizeId(raw: string): string {
  const cleaned = raw.trim().replace(/[^a-zA-Z0-9_-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 64);
  return SAFE_ID_RE.test(cleaned) ? cleaned : `m-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
}

function isValidAetherNet(data: unknown): data is ExportedAetherNet {
  if (!data || typeof data !== "object") return false;
  const d = data as Partial<ExportedAetherNet>;
  return Boolean(
    d.format === "aether-lab-json-v1" &&
      typeof d.name === "string" &&
      d.name.length <= 200 &&
      Array.isArray(d.sizes) &&
      d.sizes.length >= 2 &&
      d.sizes.every(n => typeof n === "number" && Number.isFinite(n) && n >= 1) &&
      Array.isArray(d.layers),
  );
}

function readLocalPassedLessons(): string[] {
  try {
    if (typeof localStorage === "undefined") return [];
    const raw = localStorage.getItem(PASSED_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      return Object.entries(parsed)
        .filter(([k, v]) => Boolean(v) && SAFE_ID_RE.test(k))
        .map(([k]) => k);
    }
  } catch {
    // ignore storage errors
  }
  return [];
}

function writeLocalPassedLessons(passedLessons: readonly string[]) {
  try {
    if (typeof localStorage === "undefined") return;
    const map: Record<string, boolean> = {};
    for (const id of passedLessons) {
      if (SAFE_ID_RE.test(id)) map[id] = true;
    }
    localStorage.setItem(PASSED_STORAGE_KEY, JSON.stringify(map));
  } catch {
    // ignore storage errors
  }
}

function loadInitialLocalState(): { profile: StudentProfile; passedLessons: string[]; updatedAt: number } {
  const defaultProfile: StudentProfile = { studentName: "", schoolOrClass: "", notes: "" };
  const fromPassedMap = readLocalPassedLessons();
  try {
    if (typeof localStorage !== "undefined") {
      const raw = localStorage.getItem(WORKSPACE_STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === "object") {
          const p = parsed.profile && typeof parsed.profile === "object" ? parsed.profile : {};
          const profile: StudentProfile = {
            studentName: typeof p.studentName === "string" ? p.studentName.slice(0, 200) : "",
            schoolOrClass: typeof p.schoolOrClass === "string" ? p.schoolOrClass.slice(0, 200) : "",
            notes: typeof p.notes === "string" ? p.notes.slice(0, 50000) : "",
          };
          const wsPassed = Array.isArray(parsed.passedLessons)
            ? parsed.passedLessons.filter((x: unknown): x is string => typeof x === "string" && SAFE_ID_RE.test(x))
            : [];
          const mergedPassed = Array.from(new Set([...wsPassed, ...fromPassedMap]));
          const updatedAt = typeof parsed.updatedAt === "number" ? parsed.updatedAt : Date.now();
          return { profile, passedLessons: mergedPassed, updatedAt };
        }
      }
    }
  } catch {
    // ignore storage errors
  }
  return { profile: defaultProfile, passedLessons: fromPassedMap, updatedAt: Date.now() };
}

function createInitialState(): StudentWorkspaceState {
  const local = loadInitialLocalState();
  return {
    backendMode: "browser-storage",
    workspacePath: null,
    syncing: false,
    lastSyncedAt: null,
    syncError: null,
    profile: local.profile,
    passedLessons: local.passedLessons,
    savedModels: [...listSavedModels()],
    updatedAt: local.updatedAt,
  };
}

let state: StudentWorkspaceState = createInitialState();

function persistLocalWorkspace() {
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(
        WORKSPACE_STORAGE_KEY,
        JSON.stringify({
          format: "aether-student-workspace-v1",
          updatedAt: state.updatedAt,
          profile: state.profile,
          passedLessons: state.passedLessons,
        }),
      );
    }
  } catch {
    // ignore quota or disabled storage errors
  }
  writeLocalPassedLessons(state.passedLessons);
}

function emitChange() {
  for (const fn of listeners) fn();
}

/** Push current workspace state to `/workspace-api/workspace` when connected to local OS Documents folder. */
export async function syncWorkspaceToBackend(): Promise<boolean> {
  if (state.backendMode !== "documents-folder" || !activeFetch) return false;
  state = { ...state, syncing: true, syncError: null };
  emitChange();
  try {
    const res = await activeFetch("workspace-api/workspace", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        profile: state.profile,
        passedLessons: state.passedLessons,
        savedModels: state.savedModels,
        ...(latestCoursesSummary ? { coursesSummary: latestCoursesSummary } : {}),
      }),
    });
    if (!res.ok) {
      throw new Error(`Sync returned HTTP ${res.status}`);
    }
    const now = Date.now();
    state = { ...state, syncing: false, lastSyncedAt: now, syncError: null };
    emitChange();
    return true;
  } catch (err) {
    state = {
      ...state,
      syncing: false,
      syncError: err instanceof Error ? err.message : "Local folder sync unavailable; saved in browser storage.",
    };
    emitChange();
    return false;
  }
}

// Keep StudentWorkspaceState.savedModels live-bridged with src/train/savedModels.ts
subscribeSavedModels(() => {
  if (hydratingModels) return;
  state = {
    ...state,
    savedModels: [...listSavedModels()],
    updatedAt: Date.now(),
  };
  persistLocalWorkspace();
  emitChange();
  if (state.backendMode === "documents-folder") {
    void syncWorkspaceToBackend();
  }
});

function isStudioHostedPage(): boolean {
  return typeof document !== "undefined" && document.querySelector('meta[name="aether-app"]') !== null;
}

/**
 * Probe local loopback `/workspace-api/info` (Desktop Electron shell or `python3 start.py`).
 * Honors `AGENTS.md`: never calls Studio host APIs, and seamlessly falls back to `localStorage` when static/hosted.
 */
export async function initStudentWorkspace(opts?: {
  fetchImpl?: typeof fetch;
  force?: boolean;
}): Promise<StudentWorkspaceState> {
  if (opts?.fetchImpl) {
    activeFetch = opts.fetchImpl;
  } else if (!activeFetch && typeof fetch === "function") {
    activeFetch = fetch.bind(globalThis);
  }

  if (initializedOnce && !opts?.force) return state;
  initializedOnce = true;

  // Refresh local snapshot first in case localStorage changed prior to init
  const freshLocal = loadInitialLocalState();
  state = {
    ...state,
    profile: {
      studentName: state.profile.studentName || freshLocal.profile.studentName,
      schoolOrClass: state.profile.schoolOrClass || freshLocal.profile.schoolOrClass,
      notes: state.profile.notes || freshLocal.profile.notes,
    },
    passedLessons: Array.from(new Set([...state.passedLessons, ...freshLocal.passedLessons])),
    savedModels: [...listSavedModels()],
  };

  if (!opts?.fetchImpl && isStudioHostedPage()) {
    state = { ...state, backendMode: "browser-storage", workspacePath: null, syncError: null };
    persistLocalWorkspace();
    emitChange();
    return state;
  }

  if (!activeFetch) {
    persistLocalWorkspace();
    emitChange();
    return state;
  }

  try {
    const infoRes = await activeFetch("workspace-api/info", { method: "GET" });
    if (!infoRes.ok) {
      state = { ...state, backendMode: "browser-storage", workspacePath: null, syncError: null };
      persistLocalWorkspace();
      emitChange();
      return state;
    }
    const contentType = infoRes.headers?.get?.("content-type") ?? "application/json";
    if (!contentType.includes("json")) {
      state = { ...state, backendMode: "browser-storage", workspacePath: null, syncError: null };
      persistLocalWorkspace();
      emitChange();
      return state;
    }
    const info = (await infoRes.json()) as { enabled?: boolean; workspacePath?: string };
    if (!info?.enabled || typeof info.workspacePath !== "string") {
      state = { ...state, backendMode: "browser-storage", workspacePath: null, syncError: null };
      persistLocalWorkspace();
      emitChange();
      return state;
    }

    // Connected to ~/Documents/Aether Lab Workspace! Hydrate & merge cleanly.
    const wsRes = await activeFetch("workspace-api/workspace", { method: "GET" });
    if (wsRes.ok) {
      const disk = (await wsRes.json()) as Partial<StudentWorkspaceBundle>;
      const diskProfile: Partial<StudentProfile> = disk.profile && typeof disk.profile === "object" ? disk.profile : {};
      const mergedProfile: StudentProfile = {
        studentName: (typeof diskProfile.studentName === "string" && diskProfile.studentName) || state.profile.studentName,
        schoolOrClass: (typeof diskProfile.schoolOrClass === "string" && diskProfile.schoolOrClass) || state.profile.schoolOrClass,
        notes: (typeof diskProfile.notes === "string" && diskProfile.notes) || state.profile.notes,
      };
      const diskPassed = Array.isArray(disk.passedLessons)
        ? disk.passedLessons.filter((id): id is string => typeof id === "string" && SAFE_ID_RE.test(id))
        : [];
      const mergedPassed = Array.from(new Set([...diskPassed, ...state.passedLessons]));

      const byId = new Map<string, SavedModelRecord>();
      for (const localModel of listSavedModels()) {
        byId.set(localModel.id, localModel);
      }
      if (Array.isArray(disk.savedModels)) {
        for (const dm of disk.savedModels) {
          if (isValidSavedModelRecord(dm)) {
            const existing = byId.get(dm.id);
            if (!existing || dm.savedAt >= existing.savedAt) {
              byId.set(dm.id, dm);
            }
          }
        }
      }
      const mergedModels = Array.from(byId.values())
        .sort((a, b) => b.savedAt - a.savedAt)
        .slice(0, MAX_SAVED_MODELS);

      hydratingModels = true;
      try {
        replaceSavedModels(mergedModels);
      } finally {
        hydratingModels = false;
      }

      state = {
        ...state,
        backendMode: "documents-folder",
        workspacePath: info.workspacePath,
        profile: mergedProfile,
        passedLessons: mergedPassed,
        savedModels: mergedModels,
        updatedAt: Date.now(),
        syncError: null,
      };
      persistLocalWorkspace();
      emitChange();
      await syncWorkspaceToBackend();
      return state;
    }
  } catch {
    // Expected when served from static HTTP, file://, or offline browser cache: silently use localStorage
  }

  state = { ...state, backendMode: "browser-storage", workspacePath: null, syncError: null };
  persistLocalWorkspace();
  emitChange();
  return state;
}

/** Ensure auto-sync initializes once in browser environments. */
export function ensureWorkspaceAutoSync() {
  if (typeof window !== "undefined" && !initializedOnce) {
    void initStudentWorkspace();
  }
}

export function getStudentWorkspaceState(): StudentWorkspaceState {
  return state;
}

export function subscribeStudentWorkspace(fn: WorkspaceListener): () => void {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

/** React hook returning live Student Workspace state (auto-probing local Documents folder on mount). */
export function useStudentWorkspace(): StudentWorkspaceState {
  const [snap, setSnap] = useState<StudentWorkspaceState>(() => getStudentWorkspaceState());
  useEffect(() => {
    const unsub = subscribeStudentWorkspace(() => setSnap({ ...getStudentWorkspaceState() }));
    ensureWorkspaceAutoSync();
    return unsub;
  }, []);
  return snap;
}

export function updateStudentProfile(patch: Partial<StudentProfile>): StudentWorkspaceState {
  state = {
    ...state,
    profile: {
      studentName: (patch.studentName !== undefined ? patch.studentName : state.profile.studentName).slice(0, 200),
      schoolOrClass: (patch.schoolOrClass !== undefined ? patch.schoolOrClass : state.profile.schoolOrClass).slice(0, 200),
      notes: (patch.notes !== undefined ? patch.notes : state.profile.notes).slice(0, 50000),
    },
    updatedAt: Date.now(),
  };
  persistLocalWorkspace();
  emitChange();
  if (state.backendMode === "documents-folder") {
    void syncWorkspaceToBackend();
  }
  return state;
}

export function markWorkspaceLessonPassed(lessonId: string): StudentWorkspaceState {
  if (!SAFE_ID_RE.test(lessonId) || state.passedLessons.includes(lessonId)) return state;
  state = {
    ...state,
    passedLessons: [...state.passedLessons, lessonId],
    updatedAt: Date.now(),
  };
  persistLocalWorkspace();
  emitChange();
  if (state.backendMode === "documents-folder") {
    void syncWorkspaceToBackend();
  }
  return state;
}

export function syncPassedLessonsMap(passedMap: Record<string, boolean>): StudentWorkspaceState {
  const incoming = Object.entries(passedMap)
    .filter(([id, ok]) => Boolean(ok) && SAFE_ID_RE.test(id))
    .map(([id]) => id);
  const merged = Array.from(new Set([...state.passedLessons, ...incoming]));
  if (merged.length === state.passedLessons.length && merged.every((id, i) => id === state.passedLessons[i])) {
    return state;
  }
  state = {
    ...state,
    passedLessons: merged,
    updatedAt: Date.now(),
  };
  persistLocalWorkspace();
  emitChange();
  if (state.backendMode === "documents-folder") {
    void syncWorkspaceToBackend();
  }
  return state;
}

export function setCoursesSummaryForPortfolio(summary: readonly CourseProgressItem[]) {
  latestCoursesSummary = [...summary];
}

export function normalizeCoursesSummary(
  coursesSummary?: readonly CourseSummaryInput[],
  passedOverride?: ((id: string) => boolean) | Record<string, boolean>,
): CourseProgressItem[] {
  if (!coursesSummary || coursesSummary.length === 0) return [];
  const passedSet = new Set(state.passedLessons);
  const checkPassed = (id: string): boolean => {
    if (passedSet.has(id)) return true;
    if (typeof passedOverride === "function") return Boolean(passedOverride(id));
    if (passedOverride && typeof passedOverride === "object") return Boolean(passedOverride[id]);
    return false;
  };
  return coursesSummary.map(item => {
    if ("lessons" in item) {
      const passedCount = item.lessons.filter(l => checkPassed(l.id)).length;
      return {
        id: item.id,
        label: item.label,
        passedCount,
        totalCount: item.lessons.length,
      };
    }
    return {
      id: item.id,
      label: item.label,
      passedCount: item.passedCount,
      totalCount: item.totalCount,
    };
  });
}

/** Export the entire Student Workspace (profile, notes, passed lessons, and all trained models) as portable JSON. */
export function exportWorkspaceBundleJson(): string {
  const bundle: StudentWorkspaceBundle = {
    format: "aether-student-workspace-v1",
    exportedAt: new Date().toISOString(),
    updatedAt: state.updatedAt,
    profile: { ...state.profile },
    passedLessons: [...state.passedLessons],
    savedModels: [...listSavedModels()],
  };
  return JSON.stringify(bundle, null, 2) + "\n";
}

/**
 * Import a portable `.aether-workspace.json` bundle (or a single `.aethernet.json` trained network file)
 * into the active Student Workspace, updating `savedModels`, `localStorage`, and local OS folder if connected.
 */
export function importWorkspaceBundleJson(
  raw: string,
  opts?: { mode?: "merge" | "replace" },
): StudentWorkspaceBundle {
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    throw new Error("Could not parse JSON file. Choose a valid .aether-workspace.json or .aethernet.json file.");
  }

  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error("Invalid workspace file: expected a JSON object.");
  }

  const obj = parsed as Record<string, unknown>;

  // Support importing a single .aethernet.json starter/student model seamlessly too
  if (obj.format === "aether-lab-json-v1") {
    if (!isValidAetherNet(obj)) {
      throw new Error("Invalid Aether Lab network file (.aethernet.json).");
    }
    const rec = upsertSavedModelRecord({
      id: sanitizeId(obj.name || "imported-net"),
      savedAt: Date.now(),
      task: "2d-studio",
      data: obj,
    });
    state = {
      ...state,
      savedModels: [...listSavedModels()],
      updatedAt: Date.now(),
    };
    persistLocalWorkspace();
    emitChange();
    if (state.backendMode === "documents-folder") {
      void syncWorkspaceToBackend();
    }
    return {
      format: "aether-student-workspace-v1",
      exportedAt: new Date().toISOString(),
      updatedAt: state.updatedAt,
      profile: { ...state.profile },
      passedLessons: [...state.passedLessons],
      savedModels: [rec],
    };
  }

  if (obj.format !== "aether-student-workspace-v1") {
    throw new Error('Unsupported workspace format. Expected "aether-student-workspace-v1".');
  }

  const replace = opts?.mode === "replace";
  const profRaw = obj.profile && typeof obj.profile === "object" && !Array.isArray(obj.profile)
    ? (obj.profile as Record<string, unknown>)
    : {};

  const importedProfile: StudentProfile = {
    studentName: typeof profRaw.studentName === "string" ? profRaw.studentName.slice(0, 200) : "",
    schoolOrClass: typeof profRaw.schoolOrClass === "string" ? profRaw.schoolOrClass.slice(0, 200) : "",
    notes: typeof profRaw.notes === "string" ? profRaw.notes.slice(0, 50000) : "",
  };

  const nextProfile: StudentProfile = replace
    ? importedProfile
    : {
        studentName: importedProfile.studentName || state.profile.studentName,
        schoolOrClass: importedProfile.schoolOrClass || state.profile.schoolOrClass,
        notes: importedProfile.notes || state.profile.notes,
      };

  const rawPassed = Array.isArray(obj.passedLessons) ? obj.passedLessons : [];
  const validPassed = rawPassed.filter((id): id is string => typeof id === "string" && SAFE_ID_RE.test(id));
  const nextPassed = replace ? Array.from(new Set(validPassed)) : Array.from(new Set([...state.passedLessons, ...validPassed]));

  const rawModels = Array.isArray(obj.savedModels) ? obj.savedModels : [];
  const importedModels: SavedModelRecord[] = [];
  for (const item of rawModels) {
    if (!item || typeof item !== "object") continue;
    const m = item as Record<string, unknown>;
    if (!isValidAetherNet(m.data)) continue;
    const id = typeof m.id === "string" ? sanitizeId(m.id) : sanitizeId(m.data.name || "model");
    const task = typeof m.task === "string" && VALID_TASKS.has(m.task as SavedModelTask) ? (m.task as SavedModelTask) : "2d-studio";
    const dataset = typeof m.dataset === "string" && SAFE_ID_RE.test(m.dataset) ? m.dataset : undefined;
    const savedAt = typeof m.savedAt === "number" && Number.isFinite(m.savedAt) ? m.savedAt : Date.now();
    importedModels.push({
      id,
      savedAt,
      task,
      ...(dataset ? { dataset } : {}),
      data: m.data,
    });
  }

  const byId = new Map<string, SavedModelRecord>();
  if (!replace) {
    for (const existing of listSavedModels()) {
      byId.set(existing.id, existing);
    }
  }
  for (const im of importedModels) {
    byId.set(im.id, im);
  }
  const mergedModels = Array.from(byId.values())
    .sort((a, b) => b.savedAt - a.savedAt)
    .slice(0, MAX_SAVED_MODELS);

  hydratingModels = true;
  try {
    replaceSavedModels(mergedModels);
  } finally {
    hydratingModels = false;
  }

  const now = Date.now();
  state = {
    ...state,
    profile: nextProfile,
    passedLessons: nextPassed,
    savedModels: mergedModels,
    updatedAt: now,
  };
  persistLocalWorkspace();
  emitChange();
  if (state.backendMode === "documents-folder") {
    void syncWorkspaceToBackend();
  }

  return {
    format: "aether-student-workspace-v1",
    exportedAt: new Date(now).toISOString(),
    updatedAt: now,
    profile: { ...nextProfile },
    passedLessons: [...nextPassed],
    savedModels: [...mergedModels],
  };
}

/** Format a clean, printable Teacher Grading & Portfolio Report in GitHub-Flavored Markdown. */
export function exportStudentReportMarkdown(coursesSummary?: readonly CourseSummaryInput[]): string {
  const courses = normalizeCoursesSummary(coursesSummary);
  const models = listSavedModels();
  const student = state.profile.studentName.trim() || "Unnamed Student";
  const school = state.profile.schoolOrClass.trim() || "Not specified";
  const dateStr = new Date().toISOString().slice(0, 10);

  const totalPassedFromCourses = courses.reduce((acc, c) => acc + c.passedCount, 0);
  const totalAvailableFromCourses = courses.reduce((acc, c) => acc + c.totalCount, 0);
  const overallPassed = Math.max(state.passedLessons.length, totalPassedFromCourses);

  const lines: string[] = [
    `# Aether Lab — Student Progress & Portfolio Report`,
    ``,
    `- **Student:** ${student}`,
    `- **Class / School:** ${school}`,
    `- **Date Generated:** ${dateStr}`,
    `- **Workspace Storage:** ${state.backendMode === "documents-folder" && state.workspacePath ? `Local Folder (\`${state.workspacePath}\`)` : "Portable Browser Workspace"}`,
    `- **Lessons Passed:** ${totalAvailableFromCourses > 0 ? `${overallPassed} / ${totalAvailableFromCourses} (${Math.round((overallPassed / totalAvailableFromCourses) * 100)}%)` : `${overallPassed}`}`,
    `- **Saved Neural Networks:** ${models.length}`,
    ``,
  ];

  if (courses.length > 0) {
    lines.push(
      `## Course Progress Breakdown`,
      ``,
      `| Course | Completed | Progress | Status |`,
      `| :--- | :---: | :---: | :--- |`,
    );
    for (const c of courses) {
      const pct = c.totalCount > 0 ? Math.round((c.passedCount / c.totalCount) * 100) : 0;
      const status = c.totalCount > 0 && c.passedCount >= c.totalCount ? "Complete" : c.passedCount > 0 ? "In Progress" : "Not Started";
      lines.push(`| ${c.label} | ${c.passedCount} / ${c.totalCount} | ${pct}% | ${status} |`);
    }
    lines.push(``);
  }

  lines.push(`## Trained Neural Networks (${models.length})`, ``);
  if (models.length === 0) {
    lines.push(`_No trained neural networks saved yet._`, ``);
  } else {
    lines.push(
      `| Network Name | Topology | Weight Regime | Learning Rule | Task / Dataset | Epochs | Accuracy | Loss |`,
      `| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |`,
    );
    for (const m of models) {
      const topo = m.data.sizes.join(" → ");
      const taskLabel = m.dataset ? `${m.task} (${m.dataset})` : m.task;
      const acc = `${(m.data.accuracy * 100).toFixed(1)}%`;
      const loss = Number(m.data.loss).toFixed(4);
      lines.push(
        `| ${m.data.name.replace(/\|/g, "\\|")} | \`${topo}\` | \`${m.data.regime}\` | \`${m.data.rule}\` | ${taskLabel} | ${m.data.epoch} | **${acc}** | ${loss} |`,
      );
    }
    lines.push(``);
  }

  lines.push(`## Student Lab Notes & Reflections`, ``);
  if (state.profile.notes.trim()) {
    lines.push(state.profile.notes.trim(), ``);
  } else {
    lines.push(`_No lab notes recorded._`, ``);
  }

  if (state.passedLessons.length > 0) {
    lines.push(`## Verified Passed Lesson IDs`, ``, state.passedLessons.map(id => `\`${id}\``).join(", "), ``);
  }

  return lines.join("\n");
}

export function slugifyFilenamePart(text: string, fallback: string): string {
  const clean = text.trim().toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 40);
  return clean || fallback;
}

export function triggerBrowserDownload(content: string, filename: string, mimeType = "application/json") {
  if (typeof document === "undefined") return;
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function downloadWorkspaceBundle() {
  const slug = slugifyFilenamePart(state.profile.studentName, "student");
  const dateStr = new Date().toISOString().slice(0, 10);
  triggerBrowserDownload(exportWorkspaceBundleJson(), `${slug}-${dateStr}.aether-workspace.json`, "application/json");
}

export function downloadStudentReportMarkdown(coursesSummary?: readonly CourseSummaryInput[]) {
  const slug = slugifyFilenamePart(state.profile.studentName, "student");
  const dateStr = new Date().toISOString().slice(0, 10);
  triggerBrowserDownload(exportStudentReportMarkdown(coursesSummary), `${slug}-aether-lab-report-${dateStr}.md`, "text/markdown;charset=utf-8");
}

// Re-export model helpers so workspace consumers have a single cohesive store API
export { saveTrainedModel, deleteSavedModel };

/** Reset in-memory & cached state for isolated unit tests. */
export function resetStudentWorkspaceForTests() {
  initializedOnce = false;
  latestCoursesSummary = null;
  activeFetch = typeof fetch === "function" ? fetch.bind(globalThis) : null;
  resetSavedModelsCache();
  state = createInitialState();
  emitChange();
}

// Auto-connect in browser windows (safe no-op in Node/Vitest)
ensureWorkspaceAutoSync();
