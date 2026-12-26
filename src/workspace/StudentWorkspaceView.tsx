import { useEffect, useMemo, useRef, useState, type DragEvent } from "react";
import { AetherIcon, Button, FieldRow } from "@aether/ui";
import type { LessonView } from "../App";
import type { DemoTargetId } from "../networks/catalog";
import { deleteSavedModel, type SavedModelRecord } from "../train/savedModels";
import { downloadTrainedNetwork } from "../train/trainerEngine";
import {
  downloadStudentReportMarkdown,
  downloadWorkspaceBundle,
  importWorkspaceBundleJson,
  normalizeCoursesSummary,
  setCoursesSummaryForPortfolio,
  slugifyFilenamePart,
  syncPassedLessonsMap,
  syncWorkspaceToBackend,
  updateStudentProfile,
  useStudentWorkspace,
  type CourseSummaryInput,
} from "./studentWorkspace";
import "./workspace.css";

export type StudentWorkspaceViewProps = {
  /** Course catalog or precomputed progress items for course-by-course progress bars & grading reports. */
  courses?: readonly CourseSummaryInput[];
  /** Passed lesson lookup from App/Home (`(id) => boolean` or `Record<string, boolean>`). */
  passed?: ((id: string) => boolean) | Record<string, boolean>;
  /** Open any lesson/demo/viewer by ID (with optional preset such as a savedModel ID). */
  onOpen?: (id: string, preset?: string | null) => void;
  /** Open Train a Network Studio (`nn-4`), optionally preloaded with a saved model ID. */
  onOpenStudio?: (savedModelId?: string) => void;
  /** Launch an interactive benchmark demo (`demo-classify`, `demo-segment`, `demo-maze`, `nn-4`). */
  onLaunchDemo?: (demoId: DemoTargetId, presetKey?: string) => void;
  /** Inspect a saved model in the Network File Viewer (`networks-open`). */
  onInspectSaved?: (savedModelId: string) => void;
  /** Notify parent shell if imported bundle adds newly passed lessons. */
  onPassedLessonsChange?: (passedIds: string[]) => void;
};

function formatDisplayPath(rawPath: string | null): string {
  if (!rawPath) return "Browser Local Storage (Portable Mode)";
  const unixMatch = rawPath.match(/^\/Users\/[^/]+\/(.+)$/) ?? rawPath.match(/^\/home\/[^/]+\/(.+)$/);
  if (unixMatch) return `~/${unixMatch[1]}`;
  return rawPath;
}

function demoForModel(m: SavedModelRecord): { demoId: DemoTargetId; label: string } {
  if (m.task === "classify") return { demoId: "demo-classify", label: "Image Classify" };
  if (m.task === "segment") return { demoId: "demo-segment", label: "Segmentation" };
  if (m.task === "maze") return { demoId: "demo-maze", label: "Maze CTM" };
  return { demoId: "demo-classify", label: "Benchmark Demo" };
}

function SavedNetSchematic({ sizes }: { sizes: readonly number[] }) {
  const W = 220, H = 54;
  const x = (i: number) => (sizes.length <= 1 ? W / 2 : 24 + ((W - 48) * i) / (sizes.length - 1));
  const ys = (n: number) => {
    const k = Math.min(Math.max(1, n), 6);
    const gap = Math.min(8, (H - 14) / Math.max(1, k));
    return Array.from({ length: k }, (_, i) => H / 2 + (i - (k - 1) / 2) * gap);
  };
  return (
    <svg className="sw-mini-svg" viewBox={`0 0 ${W} ${H}`} aria-hidden="true">
      {sizes.slice(0, -1).map((n, ci) =>
        ys(n).flatMap((ay, i) =>
          ys(sizes[ci + 1]).map((by, j) => (
            <line
              key={`${ci}-${i}-${j}`}
              x1={x(ci)}
              y1={ay}
              x2={x(ci + 1)}
              y2={by}
              stroke="var(--aether-color-border)"
              strokeOpacity={0.55}
              strokeWidth={0.8}
            />
          )),
        ),
      )}
      {sizes.map((n, ci) =>
        ys(n).map((y, i) => (
          <circle
            key={`${ci}-${i}`}
            cx={x(ci)}
            cy={y}
            r={3}
            fill={ci === sizes.length - 1 ? "var(--aether-color-accent)" : ci === 0 ? "var(--aether-color-text-dim)" : "var(--aether-color-bg-panel)"}
            stroke="var(--aether-color-text-dim)"
            strokeWidth={1}
          />
        )),
      )}
    </svg>
  );
}

/**
 * School-ready Student Workspace & Portfolio Manager:
 * - Shows active storage backend (`~/Documents/Aether Lab Workspace` vs Browser Storage)
 * - Edits Student Profile & Lab Notes with live auto-save
 * - Summarizes Course Progress & Saved Student Networks
 * - Exports/Imports portable `.aether-workspace.json` bundles for shared school computers & Chromebooks
 * - Generates formatted Teacher Grading Reports (`.md`)
 */
export function StudentWorkspaceView({
  courses,
  passed,
  onOpen,
  onOpenStudio,
  onLaunchDemo,
  onInspectSaved,
  onPassedLessonsChange,
}: StudentWorkspaceViewProps) {
  const ws = useStudentWorkspace();
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [statusMessage, setStatusMessage] = useState<{ text: string; isError?: boolean } | null>(null);

  // Sync any passedMap from App into the Student Workspace store
  useEffect(() => {
    if (passed && typeof passed === "object") {
      syncPassedLessonsMap(passed);
    } else if (typeof passed === "function" && courses) {
      const map: Record<string, boolean> = {};
      for (const c of courses) {
        if ("lessons" in c) {
          for (const l of c.lessons) {
            if (passed(l.id)) map[l.id] = true;
          }
        }
      }
      if (Object.keys(map).length > 0) syncPassedLessonsMap(map);
    }
  }, [passed, courses]);

  const courseBreakdown = useMemo(
    () => normalizeCoursesSummary(courses, passed),
    [courses, passed, ws.passedLessons],
  );

  useEffect(() => {
    if (courseBreakdown.length > 0) {
      setCoursesSummaryForPortfolio(courseBreakdown);
    }
  }, [courseBreakdown]);

  const totalPassedFromCourses = courseBreakdown.reduce((sum, c) => sum + c.passedCount, 0);
  const totalAvailableLessons = courseBreakdown.reduce((sum, c) => sum + c.totalCount, 0);
  const overallPassed = Math.max(ws.passedLessons.length, totalPassedFromCourses);

  const openStudio = (savedId?: string) => {
    if (onOpenStudio) onOpenStudio(savedId);
    else if (onOpen) onOpen("nn-4", savedId ?? null);
  };

  const testInDemo = (m: SavedModelRecord) => {
    const target = demoForModel(m);
    if (m.task === "2d-studio") {
      if (onInspectSaved) onInspectSaved(m.id);
      else if (onOpen) onOpen("networks-open", m.id);
      else if (onLaunchDemo) onLaunchDemo("nn-4", m.id);
      return;
    }
    if (onLaunchDemo) onLaunchDemo(target.demoId, m.id);
    else if (onOpen) onOpen(target.demoId, m.id);
  };

  const handleImportFile = async (file?: File | null) => {
    if (!file) return;
    try {
      const raw = await file.text();
      const imported = importWorkspaceBundleJson(raw);
      if (onPassedLessonsChange) onPassedLessonsChange(imported.passedLessons);
      setStatusMessage({
        text: `Imported "${file.name}" — ${imported.savedModels.length} saved network${imported.savedModels.length === 1 ? "" : "s"} and ${imported.passedLessons.length} passed lesson${imported.passedLessons.length === 1 ? "" : "s"} active.`,
      });
    } catch (err) {
      setStatusMessage({
        text: err instanceof Error ? err.message : "Failed to import workspace file.",
        isError: true,
      });
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    const file = e.dataTransfer.files?.[0];
    if (file) void handleImportFile(file);
  };

  const handleManualSync = async () => {
    const ok = await syncWorkspaceToBackend();
    setStatusMessage(
      ok
        ? { text: `Synced profile, ${overallPassed} passed lessons, and ${ws.savedModels.length} models to ${formatDisplayPath(ws.workspacePath)}.` }
        : { text: "Saved in browser storage. Launch Aether Lab Desktop or python3 start.py for automatic Documents folder sync." },
    );
  };

  const isDocsFolder = ws.backendMode === "documents-folder";

  return (
    <div className="sw-page" onDragOver={e => e.preventDefault()} onDrop={handleDrop}>
      <input
        ref={fileInputRef}
        type="file"
        accept=".json,.aether-workspace.json,.aethernet.json"
        hidden
        onChange={e => {
          void handleImportFile(e.target.files?.[0]);
          e.target.value = "";
        }}
      />

      {/* 1. Workspace Status & Folder Path + Portable Bundle / Grading Actions */}
      <section className="sw-status-card" data-mode={ws.backendMode} aria-label="Workspace storage status">
        <div className="sw-status-main">
          <span className="sw-status-icon">
            <AetherIcon name={isDocsFolder ? "folder" : "internaldrive"} />
          </span>
          <div className="sw-status-copy">
            <div className="sw-status-head">
              <h3>Student Workspace</h3>
              <span className="sw-badge" data-ok={isDocsFolder}>
                <AetherIcon name={isDocsFolder ? "check" : "workspace"} />
                {isDocsFolder ? "Auto-Saving to Documents Folder" : "Browser Storage · Portable Mode"}
              </span>
            </div>
            <code className="sw-path" title={ws.workspacePath ?? "Saved locally in this browser"}>
              {formatDisplayPath(ws.workspacePath)}
            </code>
            <p className="sw-sub">
              {isDocsFolder
                ? "Every passed lesson, lab note, and trained network (.aethernet.json) writes directly to your computer's Documents folder — 100% offline, zero cloud account needed."
                : "Running in static/browser mode. On shared school computers or Chromebooks, export a .aether-workspace.json bundle at the end of class to carry your work anywhere."}
            </p>
          </div>
        </div>

        <div className="sw-actions-bar">
          {isDocsFolder && (
            <Button onClick={() => void handleManualSync()} disabled={ws.syncing}>
              <AetherIcon name="refresh" /> {ws.syncing ? "Syncing…" : "Sync Now"}
            </Button>
          )}
          <Button
            onClick={() => {
              downloadWorkspaceBundle();
              setStatusMessage({ text: "Downloaded portable .aether-workspace.json bundle." });
            }}
          >
            <AetherIcon name="export" /> Export .aether-workspace.json Bundle
          </Button>
          <Button onClick={() => fileInputRef.current?.click()}>
            <AetherIcon name="import" /> Import .aether-workspace.json Bundle
          </Button>
          <Button
            primary
            onClick={() => {
              downloadStudentReportMarkdown(courseBreakdown);
              setStatusMessage({ text: "Downloaded formatted Teacher Grading Report (.md)." });
            }}
          >
            <AetherIcon name="document-download" /> Download Teacher Grading Report (.md)
          </Button>
        </div>
      </section>

      {statusMessage && (
        <output className="sw-notice" data-error={statusMessage.isError ? "true" : undefined} aria-live="polite">
          <span>{statusMessage.text}</span>
          <Button appearance="flat" onClick={() => setStatusMessage(null)}>Dismiss</Button>
        </output>
      )}

      {/* 2. Student Profile & Lab Notes + Course Progress Breakdown */}
      <div className="sw-two-col">
        <section className="sw-panel" aria-label="Student profile and lab notes">
          <div className="sw-panel-head">
            <h3><AetherIcon name="person" /> Student Profile &amp; Lab Journal</h3>
            <span className="sw-badge">Auto-saved</span>
          </div>

          <FieldRow label="Student name" htmlFor="sw-student-name" layout="stacked">
            <input
              id="sw-student-name"
              className="sw-input"
              type="text"
              placeholder="e.g. Ada Lovelace"
              value={ws.profile.studentName}
              onChange={e => updateStudentProfile({ studentName: e.target.value })}
            />
          </FieldRow>

          <FieldRow label="Class / School / Period" htmlFor="sw-school-class" layout="stacked">
            <input
              id="sw-school-class"
              className="sw-input"
              type="text"
              placeholder="e.g. AP Computer Science · Period 3"
              value={ws.profile.schoolOrClass}
              onChange={e => updateStudentProfile({ schoolOrClass: e.target.value })}
            />
          </FieldRow>

          <FieldRow
            label="Lab notes & observations"
            htmlFor="sw-lab-notes"
            layout="stacked"
            help="Included automatically in your .aether-workspace.json bundle and Teacher Grading Report (.md)."
          >
            <textarea
              id="sw-lab-notes"
              className="sw-textarea"
              placeholder="Record observations from your experiments (e.g. BitNet b1.58 vs Float32 accuracy, capacitor timing, or maze OOD generalization)…"
              value={ws.profile.notes}
              onChange={e => updateStudentProfile({ notes: e.target.value })}
            />
          </FieldRow>
        </section>

        <section className="sw-panel" aria-label="Course progress breakdown">
          <div className="sw-panel-head">
            <h3><AetherIcon name="graduationcap" /> Course Progress Breakdown</h3>
            <span className="sw-badge" data-ok={overallPassed > 0}>
              {totalAvailableLessons > 0
                ? `${overallPassed} / ${totalAvailableLessons} Passed (${Math.round((overallPassed / totalAvailableLessons) * 100)}%)`
                : `${overallPassed} Lessons Passed`}
            </span>
          </div>

          {courseBreakdown.length > 0 ? (
            <div className="sw-course-list">
              {courseBreakdown.map((c, idx) => {
                const pct = c.totalCount > 0 ? Math.round((c.passedCount / c.totalCount) * 100) : 0;
                const complete = c.totalCount > 0 && c.passedCount >= c.totalCount;
                const srcCourse = courses?.[idx];
                const nextLessonId =
                  srcCourse && "lessons" in srcCourse
                    ? (srcCourse.lessons.find(l => !ws.passedLessons.includes(l.id)) ?? srcCourse.lessons[0])?.id
                    : undefined;
                return (
                  <div key={c.id} className="sw-course-row">
                    <div className="sw-course-top">
                      <strong>{c.label}</strong>
                      <div style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
                        <span className="sw-course-count">
                          {c.passedCount}/{c.totalCount} · {pct}%
                        </span>
                        {onOpen && nextLessonId && (
                          <Button appearance="link" onClick={() => onOpen(nextLessonId)}>
                            {complete ? "Review" : c.passedCount > 0 ? "Continue →" : "Start →"}
                          </Button>
                        )}
                      </div>
                    </div>
                    <div className="sw-bar-track" aria-hidden="true">
                      <div className="sw-bar-fill" data-complete={complete} style={{ width: `${pct}%` }} />
                    </div>
                  </div>
                );
              })}
            </div>
          ) : (
            <p className="sw-sub">
              {ws.passedLessons.length > 0
                ? `Completed lessons (${ws.passedLessons.length}): ${ws.passedLessons.join(", ")}`
                : "Complete interactive challenges in any course to track your mastery here and in your Teacher Grading Report."}
            </p>
          )}
        </section>
      </div>

      {/* 3. Saved Student Networks Portfolio */}
      <section className="sw-panel" aria-label="Saved student neural networks">
        <div className="sw-panel-head">
          <h3>
            <AetherIcon name="brain" /> Saved Student Networks ({ws.savedModels.length})
          </h3>
          <div className="sw-actions-bar">
            <Button primary onClick={() => openStudio()}>
              <AetherIcon name="bolt" /> + Train New Network in Studio
            </Button>
            <Button onClick={() => fileInputRef.current?.click()}>
              <AetherIcon name="open" /> Import .aethernet.json
            </Button>
          </div>
        </div>

        {ws.savedModels.length === 0 ? (
          <div className="sw-empty">
            <AetherIcon name="layers" style={{ fontSize: 24 }} />
            <strong>No trained student networks saved yet</strong>
            <span>
              Open <b>Train a Network Studio</b> to design a Float32, BitNet b1.58, or Tri-Band network, train it live, and click <b>Save to Workspace</b> — or drop any <code>.aethernet.json</code> file onto this page.
            </span>
          </div>
        ) : (
          <div className="sw-models-grid">
            {ws.savedModels.map(m => {
              const targetDemo = demoForModel(m);
              const fileSlug = `${slugifyFilenamePart(m.data.name, m.id)}-ep${m.data.epoch}.aethernet.json`;
              return (
                <article key={m.id} className="sw-model-card">
                  <div className="sw-model-head">
                    <h4>{m.data.name}</h4>
                    <span className="sw-badge" data-ok={m.data.accuracy >= 0.85}>
                      {(m.data.accuracy * 100).toFixed(1)}% acc
                    </span>
                  </div>

                  <SavedNetSchematic sizes={m.data.sizes} />

                  <div className="sw-model-tags">
                    <span>{m.data.sizes.join(" → ")}</span>
                    <span>{m.data.regime}</span>
                    <span>{m.data.rule}</span>
                    <span>ep {m.data.epoch}</span>
                    {m.dataset && <span>{m.dataset}</span>}
                  </div>

                  <div className="sw-model-actions">
                    <Button primary onClick={() => openStudio(m.id)}>
                      <AetherIcon name="bolt" /> Open in Studio
                    </Button>
                    <Button onClick={() => testInDemo(m)}>
                      <AetherIcon name="gauge" /> {m.task === "2d-studio" ? "Test in Demo" : `Test in ${targetDemo.label}`}
                    </Button>
                    <Button onClick={() => downloadTrainedNetwork(m.data, fileSlug)}>
                      <AetherIcon name="document-download" /> Download .aethernet.json
                    </Button>
                    <Button
                      onClick={() => {
                        deleteSavedModel(m.id);
                        setStatusMessage({ text: `Removed "${m.data.name}" from workspace.` });
                      }}
                      aria-label={`Delete ${m.data.name}`}
                    >
                      <AetherIcon name="delete" /> Delete
                    </Button>
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}

/**
 * Full `LessonView` hook adapter so `StudentWorkspaceView` can also be mounted directly as a
 * top-level workspace route inside `App.tsx` (alongside `NetworksCatalogView` and `ModelViewer`).
 */
export function useStudentWorkspaceView(props: StudentWorkspaceViewProps = {}): LessonView {
  const ws = useStudentWorkspace();
  const courseBreakdown = useMemo(
    () => normalizeCoursesSummary(props.courses, props.passed),
    [props.courses, props.passed, ws.passedLessons],
  );

  return {
    passed: false,
    hideWorkspaces: true,
    tabs: [
      {
        id: "workspace",
        label: "Student Workspace",
        groups: [
          {
            id: "portable",
            label: "Portability & Grading",
            tools: [
              { id: "export-bundle", label: "Export .aether-workspace.json", icon: <AetherIcon name="export" /> },
              { id: "export-report", label: "Grading Report (.md)", icon: <AetherIcon name="document-download" /> },
              { id: "train-studio", label: "Train Studio", icon: <AetherIcon name="bolt" /> },
            ],
          },
        ],
      },
    ],
    run: id => {
      if (id === "export-bundle") {
        downloadWorkspaceBundle();
        return "Downloaded .aether-workspace.json portable bundle.";
      }
      if (id === "export-report") {
        downloadStudentReportMarkdown(courseBreakdown);
        return "Downloaded Teacher Grading Report (.md).";
      }
      if (id === "train-studio") {
        if (props.onOpenStudio) props.onOpenStudio();
        else props.onOpen?.("nn-4");
        return "";
      }
      if (id === "check") {
        return `${ws.passedLessons.length} lessons passed and ${ws.savedModels.length} trained networks saved in your workspace.`;
      }
    },
    center: (_workspace, notice) => (
      <div className="sw-page">
        <StudentWorkspaceView {...props} />
        {notice}
      </div>
    ),
    inspector: (
      <>
        <FieldRow label="Storage mode">
          <span>{ws.backendMode === "documents-folder" ? "OS Documents Folder" : "Browser Storage"}</span>
        </FieldRow>
        <FieldRow label="Location">
          <span>{formatDisplayPath(ws.workspacePath)}</span>
        </FieldRow>
        <FieldRow label="Student">
          <span>{ws.profile.studentName || "Unnamed"}</span>
        </FieldRow>
        <FieldRow label="Class / School">
          <span>{ws.profile.schoolOrClass || "—"}</span>
        </FieldRow>
        <FieldRow label="Passed lessons">
          <span>{ws.passedLessons.length}</span>
        </FieldRow>
        <FieldRow label="Saved models">
          <span>{ws.savedModels.length}</span>
        </FieldRow>
      </>
    ),
    properties: (
      <p className="lab-note">
        Update your Student Profile, Class/Period tag, and Lab Journal directly in the workspace, or export a portable <code>.aether-workspace.json</code> bundle for shared school computers.
      </p>
    ),
    appearance: (
      <p className="lab-note">
        Every network saved from Train Studio or Live Demos uses the portable <code>aether-lab-json-v1</code> format and can be inspected, tested, or shared standalone.
      </p>
    ),
    code: `# Student Workspace Layout (Desktop & python3 start.py)\n# ~/Documents/Aether Lab Workspace/\n#   workspace.json                   <- Student profile, notes & passed lesson IDs\n#   models/<id>.aethernet.json       <- Portable trained networks (aether-lab-json-v1)\n#   portfolio/progress-summary.json  <- Auto-generated classroom portfolio summary`,
  };
}
