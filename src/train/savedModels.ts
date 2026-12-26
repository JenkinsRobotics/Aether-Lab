import { useEffect, useState } from "react";
import type { ExportedAetherNet } from "./trainerEngine";

export type SavedModelTask = "2d-studio" | "classify" | "segment" | "maze";

export type SavedModelRecord = {
  id: string;
  savedAt: number;
  task: SavedModelTask;
  dataset?: string;
  data: ExportedAetherNet;
};

const STORAGE_KEY = "aether-lab.savedModels.v1";
export const MAX_SAVED_MODELS = 24;
const SAFE_ID_RE = /^[a-zA-Z0-9_-]{1,64}$/;

type Listener = () => void;
const listeners = new Set<Listener>();
let cache: SavedModelRecord[] | null = null;

export function isValidSavedModelRecord(r: unknown): r is SavedModelRecord {
  if (!r || typeof r !== "object") return false;
  const rec = r as Partial<SavedModelRecord>;
  return Boolean(
    typeof rec.id === "string" &&
      SAFE_ID_RE.test(rec.id) &&
      rec.data &&
      typeof rec.data === "object" &&
      rec.data.format === "aether-lab-json-v1" &&
      typeof rec.data.name === "string" &&
      Array.isArray(rec.data.sizes) &&
      rec.data.sizes.length >= 2 &&
      Array.isArray(rec.data.layers),
  );
}

function readStorage(): SavedModelRecord[] {
  if (cache !== null) return cache;
  try {
    const raw = typeof localStorage !== "undefined" ? localStorage.getItem(STORAGE_KEY) : null;
    const parsed = raw ? JSON.parse(raw) : [];
    cache = Array.isArray(parsed) ? parsed.filter(isValidSavedModelRecord) : [];
  } catch {
    cache = [];
  }
  return cache;
}

function writeStorage(next: SavedModelRecord[], notify = true) {
  cache = next;
  try {
    if (typeof localStorage !== "undefined") localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
  } catch {
    // If quota is tight, keep the newest 6 models
    try {
      cache = next.slice(0, 6);
      if (typeof localStorage !== "undefined") localStorage.setItem(STORAGE_KEY, JSON.stringify(cache));
    } catch { /* ignore */ }
  }
  if (notify) {
    for (const fn of listeners) fn();
  }
}

export function listSavedModels(): SavedModelRecord[] {
  return readStorage();
}

export function getSavedModel(id: string): SavedModelRecord | undefined {
  return readStorage().find(m => m.id === id);
}

export function saveTrainedModel(data: ExportedAetherNet, task: SavedModelTask, dataset?: string): SavedModelRecord {
  const rec: SavedModelRecord = {
    id: `m-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`,
    savedAt: Date.now(),
    task,
    dataset,
    data,
  };
  const next = [rec, ...readStorage()].slice(0, MAX_SAVED_MODELS);
  writeStorage(next);
  return rec;
}

/** Upsert an imported or disk-hydrated model record while preserving safe IDs and newest-first ordering. */
export function upsertSavedModelRecord(rec: SavedModelRecord): SavedModelRecord {
  const safeId = SAFE_ID_RE.test(rec.id)
    ? rec.id
    : `m-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
  const normalized: SavedModelRecord = {
    id: safeId,
    savedAt: typeof rec.savedAt === "number" && Number.isFinite(rec.savedAt) ? rec.savedAt : Date.now(),
    task: rec.task,
    ...(rec.dataset ? { dataset: rec.dataset } : {}),
    data: rec.data,
  };
  const rest = readStorage().filter(m => m.id !== normalized.id);
  const next = [normalized, ...rest].sort((a, b) => b.savedAt - a.savedAt).slice(0, MAX_SAVED_MODELS);
  writeStorage(next);
  return normalized;
}

/** Replace the saved model store (used by Student Workspace disk hydration, bundle import, and unit tests). */
export function replaceSavedModels(records: readonly SavedModelRecord[], opts?: { notify?: boolean }) {
  const valid = records
    .filter(isValidSavedModelRecord)
    .sort((a, b) => b.savedAt - a.savedAt)
    .slice(0, MAX_SAVED_MODELS);
  writeStorage(valid, opts?.notify ?? true);
}

/** Clear cached state so unit tests with mocked localStorage start clean. */
export function resetSavedModelsCache() {
  cache = null;
}

export function deleteSavedModel(id: string) {
  writeStorage(readStorage().filter(m => m.id !== id));
}

export function subscribeSavedModels(fn: Listener): () => void {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

/** React hook that stays live-synced with all trained models saved in this workspace. */
export function useSavedModels(): SavedModelRecord[] {
  const [models, setModels] = useState<SavedModelRecord[]>(() => listSavedModels());
  useEffect(() => subscribeSavedModels(() => setModels([...listSavedModels()])), []);
  return models;
}

if (typeof window !== "undefined") {
  void import("../workspace/studentWorkspace").catch(() => {});
}

