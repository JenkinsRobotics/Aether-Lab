import { useMemo, useState } from "react";
import {
  AetherIcon,
  Button,
  MenuButton,
  SearchField,
  SegmentedControl,
  SidePanelHeader,
  TreePanel,
  type AetherIconName,
  type TreeNode,
  type WorkspaceRibbonGroup,
  type WorkspaceRibbonTab,
} from "@aether/ui";
import type { HomeCourse, HomeDemo } from "../Home";
import { NETWORK_CATALOG, type DemoTargetId, type NetworkTier } from "../networks/catalog";
import { deleteSavedModel, useSavedModels } from "../train/savedModels";
import { downloadTrainedNetwork } from "../train/trainerEngine";
import type { LessonWindow } from "./LessonWindows";

const TIER_ORDER: { id: NetworkTier; label: string }[] = [
  { id: "simple", label: "Tier 1 · Foundations" },
  { id: "trinary", label: "Tier 2 · Trinary & Quantized" },
  { id: "bio", label: "Tier 3 · Universal & Bio-Spiking" },
  { id: "frontier", label: "Tier 4 · Cortical & Unified Brain" },
];

/**
 * Left Tray Tab 3 (Graduation Cap icon — replaces Version Control):
 * Full Coursework browser for jumping across all Courses, Topics, Individual Lessons & Demos.
 */
export function CourseworkPanel({
  courses,
  demos,
  activeId,
  passed,
  onOpen,
  onOpenHome,
}: {
  courses: readonly HomeCourse[];
  demos: readonly HomeDemo[];
  activeId: string;
  passed: Record<string, boolean>;
  onOpen: (id: string) => void;
  onOpenHome: () => void;
}) {
  const nodes: TreeNode[] = useMemo(() => [
    {
      id: "cw-demos",
      label: "Demos · Network Tests",
      badge: `${demos.length}`,
      icon: <AetherIcon name="grid-3" />,
      children: demos.map(d => ({
        id: `demo:${d.id}`,
        label: d.label,
        category: "demo",
        icon: <AetherIcon name={passed[d.id] ? "check" : d.icon} />,
      })),
    },
    ...courses.map(c => {
      const done = c.lessons.filter(l => passed[l.id]).length;
      return {
        id: `cw-${c.id}`,
        label: c.label,
        badge: `${done}/${c.lessons.length}`,
        icon: <AetherIcon name={c.icon as AetherIconName} />,
        children: c.lessons.map(l => ({
          id: l.id,
          label: l.label,
          category: "lesson",
          icon: <AetherIcon name={passed[l.id] ? "check" : "play"} />,
        })),
      };
    }),
  ], [courses, demos, passed]);

  const inCourse = courses.some(c => c.lessons.some(l => l.id === activeId));
  const selectedId = inCourse ? activeId : `demo:${activeId}`;

  return (
    <TreePanel
      ariaLabel="Coursework navigator"
      title="Coursework"
      nodes={nodes}
      selectedIDs={new Set([selectedId])}
      revealSelection
      onSelect={ids => {
        const id = ids[0];
        if (!id || id === "cw-demos" || id.startsWith("cw-")) return;
        onOpen(id.startsWith("demo:") ? id.slice(5) : id);
      }}
      footer={
        <div style={{ padding: "6px 8px", display: "flex", gap: 6 }}>
          <Button onClick={onOpenHome} style={{ flex: 1 }}>← Home Dashboard</Button>
        </div>
      }
    />
  );
}

/**
 * Left Tray Tab 4 (Folder icon — replaces unused Files panel):
 * Networks manager: Create a new network, import a file, browse all 23 available architectures,
 * and manage your browser-saved trained models.
 */
export function NetworksDrawerPanel({
  onCreateNetwork,
  onOpenCatalog,
  onOpenFileViewer,
  onInspectNetwork,
  onLaunchDemo,
  onInspectSaved,
  onReloadStudio,
}: {
  onCreateNetwork: () => void;
  onOpenCatalog: () => void;
  onOpenFileViewer: () => void;
  onInspectNetwork: (networkId: string) => void;
  onLaunchDemo: (demoId: DemoTargetId, presetKey?: string) => void;
  onInspectSaved: (savedId: string) => void;
  onReloadStudio: (savedId: string) => void;
}) {
  const [scope, setScope] = useState<"available" | "saved">("available");
  const [query, setQuery] = useState("");
  const savedModels = useSavedModels();

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return NETWORK_CATALOG;
    return NETWORK_CATALOG.filter(
      n =>
        n.name.toLowerCase().includes(q) ||
        n.shortName.toLowerCase().includes(q) ||
        n.tierLabel.toLowerCase().includes(q) ||
        n.weightFormat.toLowerCase().includes(q) ||
        n.tagline.toLowerCase().includes(q),
    );
  }, [query]);

  const addMenu = [
    { id: "create", label: "Create & train new network", icon: <AetherIcon name="bolt" /> },
    { id: "catalog", label: "Open full Networks Library", icon: <AetherIcon name="grid-2" /> },
    { id: "import", label: "Import network file (.json / .onnx)", icon: <AetherIcon name="folder" /> },
  ];

  return (
    <section className="aui-files-panel" aria-label="Networks panel" style={{ height: "100%" }}>
      <div className="aui-files-panel-heading">
        <SidePanelHeader
          title="Networks"
          icon="folder"
          actions={
            <MenuButton
              className="aui-files-panel-add"
              menuClassName="aui-collection-popup"
              label="Create or open network"
              items={addMenu}
              onSelect={id => {
                if (id === "create") onCreateNetwork();
                else if (id === "catalog") onOpenCatalog();
                else if (id === "import") onOpenFileViewer();
              }}
            >
              <AetherIcon name="plus" />
            </MenuButton>
          }
        />
      </div>

      <SegmentedControl
        variant="panel"
        className="aui-files-panel-scopes"
        ariaLabel="Networks scope"
        value={scope}
        onChange={v => setScope(v as "available" | "saved")}
        options={[
          { id: "available", label: `Available (${NETWORK_CATALOG.length})`, icon: <AetherIcon name="layers" /> },
          { id: "saved", label: `Saved (${savedModels.length})`, icon: <AetherIcon name="document" /> },
        ]}
      />

      <div style={{ padding: "8px 10px 4px", display: "flex", flexDirection: "column", gap: 6 }}>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
          <Button primary onClick={onCreateNetwork}>+ Create Net</Button>
          <Button onClick={onOpenCatalog}>Tile / List</Button>
        </div>
        {scope === "available" && (
          <SearchField
            value={query}
            onQueryChange={setQuery}
            placeholder="Filter 23 networks…"
            ariaLabel="Filter available networks"
          />
        )}
      </div>

      <div className="aui-files-panel-content" style={{ overflowY: "auto", flex: 1, minHeight: 0 }}>
        {scope === "available" ? (
          <div className="lab-saved-list" style={{ paddingTop: 4 }}>
            {TIER_ORDER.map(tier => {
              const items = filtered.filter(n => n.tier === tier.id);
              if (!items.length) return null;
              return (
                <div key={tier.id} style={{ display: "flex", flexDirection: "column", gap: 5, marginBottom: 6 }}>
                  <span className="rp-sec-title" style={{ paddingLeft: 2 }}>{tier.label} ({items.length})</span>
                  {items.map(n => {
                    const primaryDemo = n.compatibleDemos[0];
                    return (
                      <div key={n.id} className="lab-saved-item">
                        <div className="lab-saved-head">
                          <strong title={n.name}>{n.shortName}</strong>
                          <span>{n.memoryFootprint}</span>
                        </div>
                        <div className="lab-saved-meta">
                          <span>{n.weightFormat}</span>
                          <span>{n.paramScale}</span>
                        </div>
                        <div className="lab-saved-actions">
                          {primaryDemo && (
                            <button
                              type="button"
                              onClick={() => onLaunchDemo(primaryDemo.id, primaryDemo.presetKey)}
                            >
                              Test →
                            </button>
                          )}
                          <button type="button" onClick={() => onInspectNetwork(n.id)}>Inspect</button>
                        </div>
                      </div>
                    );
                  })}
                </div>
              );
            })}
            {filtered.length === 0 && (
              <p className="lab-note" style={{ padding: 8 }}>No networks match “{query}”.</p>
            )}
          </div>
        ) : savedModels.length === 0 ? (
          <div className="lab-saved-list">
            <p className="lab-note">No saved networks yet. Click <b>+ Create Net</b> to design and train a network live in your browser, then save it here.</p>
            <Button primary onClick={onCreateNetwork}>Open Train Studio →</Button>
            <Button onClick={onOpenFileViewer}>Import .json / .onnx file</Button>
          </div>
        ) : (
          <div className="lab-saved-list">
            {savedModels.map(m => (
              <div key={m.id} className="lab-saved-item">
                <div className="lab-saved-head">
                  <strong title={m.data.name}>{m.data.name}</strong>
                  <span>{Math.round(m.data.accuracy * 100)}%</span>
                </div>
                <div className="lab-saved-meta">
                  <span>{m.data.sizes.join("→")}</span>
                  <span>{m.data.regime}</span>
                  <span>ep {m.data.epoch}</span>
                </div>
                <div className="lab-saved-actions">
                  <button type="button" onClick={() => onInspectSaved(m.id)}>Inspect</button>
                  {m.task === "2d-studio" && <button type="button" onClick={() => onReloadStudio(m.id)}>Load</button>}
                  <button type="button" onClick={() => downloadTrainedNetwork(m.data, `${m.data.name.toLowerCase().replace(/[^a-z0-9]+/g, "-")}-ep${m.data.epoch}.json`)}>↓ .json</button>
                  <button type="button" onClick={() => deleteSavedModel(m.id)} aria-label={`Delete ${m.data.name}`}>×</button>
                </div>
              </div>
            ))}
            <Button onClick={onOpenFileViewer}>Import .json / .onnx file</Button>
          </div>
        )}
      </div>
    </section>
  );
}

/**
 * Main Pinned Left List-Tree View (`list-tree` icon):
 * Focused strictly on THIS lesson/demo's in-lesson topics, workspace modes, quick controls,
 * analytics windows, and sibling episodes!
 */
export function LessonOutlinePanel({
  title,
  course,
  demo,
  activeId,
  workspace,
  hideWorkspaces,
  isDemo,
  isPassed,
  passed,
  lessonTabs,
  lessonGroup,
  windows,
  isWindowOpen,
  hasReport,
  bottomTab,
  onSelectWorkspace,
  onRunTool,
  onToggleWindow,
  onToggleBottom,
  onOpenLesson,
  onOpenCourseworkTab,
  onOpenNetworksTab,
}: {
  title: string;
  course: HomeCourse | undefined;
  demo: HomeDemo | undefined;
  activeId: string;
  workspace: string;
  hideWorkspaces?: boolean;
  isDemo: boolean;
  isPassed: boolean;
  passed: Record<string, boolean>;
  lessonTabs?: WorkspaceRibbonTab[];
  lessonGroup?: WorkspaceRibbonGroup;
  windows: readonly LessonWindow[];
  isWindowOpen: (id: string) => boolean;
  hasReport: boolean;
  bottomTab: "code" | "report" | null;
  onSelectWorkspace: (ws: string) => void;
  onRunTool: (id: string) => void;
  onToggleWindow: (id: string) => void;
  onToggleBottom: (tab: "code" | "report") => void;
  onOpenLesson: (id: string) => void;
  onOpenCourseworkTab: () => void;
  onOpenNetworksTab: () => void;
}) {
  const courseIdx = course ? course.lessons.findIndex(l => l.id === activeId) : -1;
  const prevLesson = course && courseIdx > 0 ? course.lessons[courseIdx - 1] : null;
  const nextLesson = course && courseIdx >= 0 && courseIdx < course.lessons.length - 1 ? course.lessons[courseIdx + 1] : null;

  const nodes: TreeNode[] = useMemo(() => {
    const list: TreeNode[] = [];

    // 1. Workspace stages (Learn / Sandbox / Challenge or Test / Sandbox / Challenge)
    if (!hideWorkspaces) {
      const stages = [
        { id: "ws:learn", label: isDemo ? "Test & Explore" : "Learn · Guided", active: workspace === "learn", icon: (isDemo ? "gauge" : "book") as AetherIconName },
        { id: "ws:sandbox", label: "Sandbox", active: workspace === "sandbox", icon: "grid-dots" as AetherIconName },
        { id: "ws:challenge", label: isPassed ? "Challenge · Passed" : "Challenge", active: workspace === "challenge", icon: (isPassed ? "check" : "flag") as AetherIconName },
      ];
      list.push({
        id: "sec-stage",
        label: "Workspace Mode",
        icon: <AetherIcon name="layers" />,
        children: [
          ...stages.map(s => ({
            id: s.id,
            label: s.label,
            badge: s.active ? "On" : undefined,
            icon: <AetherIcon name={s.active ? "check" : s.icon} />,
          })),
          { id: "act:check", label: "Check progress", icon: <AetherIcon name="check" /> },
        ],
      });
    }

    // 2. Active lesson's own in-lesson topics & controls (auto-extracted from its groups/tools)
    const groups: WorkspaceRibbonGroup[] = [];
    if (lessonTabs) {
      for (const tab of lessonTabs) {
        if (tab.id === "view" || tab.id === "lesson") continue;
        for (const g of tab.groups) groups.push(g);
      }
    } else if (lessonGroup) {
      groups.push(lessonGroup);
    }

    for (const g of groups) {
      const enabledTools = g.tools.filter(t => !t.disabled);
      if (!enabledTools.length) continue;
      list.push({
        id: `sec-grp-${g.id}`,
        label: g.label,
        badge: `${enabledTools.length}`,
        icon: <AetherIcon name="sliders" />,
        children: enabledTools.map(t => ({
          id: `tool:${t.id}`,
          label: t.label,
          badge: t.active ? "On" : undefined,
          icon: t.active ? <AetherIcon name="check" /> : t.icon,
        })),
      });
    }

    // 3. Analytics Windows & Reference Panels for THIS lesson
    const viewChildren: TreeNode[] = windows
      .filter(w => !w.unavailable)
      .map(w => ({
        id: `win:${w.id}`,
        label: w.title,
        badge: isWindowOpen(w.id) ? "Open" : undefined,
        icon: isWindowOpen(w.id) ? <AetherIcon name="check" /> : (w.icon ?? <AetherIcon name="chart-bars" />),
      }));
    if (hasReport) {
      viewChildren.push({
        id: "bot:report",
        label: "Measured Results Table",
        badge: bottomTab === "report" ? "Open" : undefined,
        icon: <AetherIcon name={bottomTab === "report" ? "check" : "chart-bars"} />,
      });
    }
    viewChildren.push({
      id: "bot:code",
      label: "Reference Code",
      badge: bottomTab === "code" ? "Open" : undefined,
      icon: <AetherIcon name={bottomTab === "code" ? "check" : "code"} />,
    });
    if (viewChildren.length > 0) {
      list.push({
        id: "sec-analytics",
        label: "Analytics & Reference",
        badge: `${viewChildren.length}`,
        icon: <AetherIcon name="chart-bars" />,
        children: viewChildren,
      });
    }

    // 4. Sibling lessons ONLY inside THIS course (not all 8 courses!)
    if (course) {
      const done = course.lessons.filter(l => passed[l.id]).length;
      list.push({
        id: "sec-course",
        label: `In ${course.label}`,
        badge: `${done}/${course.lessons.length}`,
        icon: <AetherIcon name={course.icon as AetherIconName} />,
        children: course.lessons.map(l => ({
          id: `go:${l.id}`,
          label: l.label,
          badge: l.id === activeId ? "Here" : undefined,
          icon: <AetherIcon name={l.id === activeId ? "target" : passed[l.id] ? "check" : "play"} />,
        })),
      });
    }

    return list;
  }, [hideWorkspaces, isDemo, workspace, isPassed, lessonTabs, lessonGroup, windows, isWindowOpen, hasReport, bottomTab, course, activeId, passed]);

  const selectedIDs = useMemo(() => {
    const ids = new Set<string>();
    if (!hideWorkspaces) ids.add(`ws:${workspace}`);
    if (course) ids.add(`go:${activeId}`);
    return ids;
  }, [hideWorkspaces, workspace, course, activeId]);

  return (
    <TreePanel
      ariaLabel="In-lesson topics and controls"
      title={demo && !course ? demo.label : course ? `${course.label}` : title}
      nodes={nodes}
      selectedIDs={selectedIDs}
      onSelect={ids => {
        const id = ids[0];
        if (!id) return;
        if (id.startsWith("ws:")) { onSelectWorkspace(id.slice(3)); return; }
        if (id === "act:check") { onRunTool("check"); return; }
        if (id.startsWith("tool:")) { onRunTool(id.slice(5)); return; }
        if (id.startsWith("win:")) { onToggleWindow(id.slice(4)); return; }
        if (id === "bot:report") { onToggleBottom("report"); return; }
        if (id === "bot:code") { onToggleBottom("code"); return; }
        if (id.startsWith("go:")) { onOpenLesson(id.slice(3)); return; }
      }}
      footer={
        <div style={{ padding: "6px 8px", display: "flex", flexDirection: "column", gap: 5 }}>
          {(prevLesson || nextLesson) && (
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
              <Button disabled={!prevLesson} onClick={() => prevLesson && onOpenLesson(prevLesson.id)}>← Prev</Button>
              <Button primary={Boolean(nextLesson)} disabled={!nextLesson} onClick={() => nextLesson && onOpenLesson(nextLesson.id)}>Next →</Button>
            </div>
          )}
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
            <Button onClick={onOpenCourseworkTab}>Coursework</Button>
            <Button onClick={onOpenNetworksTab}>Networks</Button>
          </div>
        </div>
      }
    />
  );
}
