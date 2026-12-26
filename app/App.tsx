import { useEffect, useState, type CSSProperties, type ReactNode } from "react";
import {
  AetherIcon, BottomPanel,
  type EnvironmentControlAction, type LayoutPreset, type WorkspacePanelState, type WorkspaceRibbonGroup, type WorkspaceRibbonTab,
} from "@aether/ui";
import { AssistantPanel } from "@aether/ui/AssistantPanel";
import { ALL_COURSES, ALL_COURSE_LESSON_IDS, resolveCourseLesson } from "../courses";
import { useBenchmarksDemo } from "../src/demos/benchmarks/BenchmarksDemo";
import { useClassifyDemo } from "../src/demos/classify/ClassifyDemo";
import { useMazeDemo } from "../src/demos/maze/MazeDemo";
import { useSegmentDemo } from "../src/demos/segment/SegmentDemo";
import { useTicTacToeDemo } from "../src/demos/tictactoe/TicTacToeDemo";
import { LabShell } from "../src/kit/LabShell";
import { CourseworkPanel, LessonOutlinePanel, NetworksDrawerPanel } from "../src/kit/LeftPanels";
import { LessonWindows, type LessonWindow, type WindowPlace } from "../src/kit/LessonWindows";
import { useModelViewer } from "../src/models/ModelLesson";
import { type DemoTargetId } from "../src/networks/catalog";
import { useNetworksCatalogView } from "../src/networks/NetworksCatalogView";
import { useNeuronLesson } from "../src/NeuronLesson";
import { useStudentWorkspaceView } from "../src/workspace/StudentWorkspaceView";
import { markWorkspaceLessonPassed, syncPassedLessonsMap } from "../src/workspace/studentWorkspace";
import { Home, type HomeDemo } from "./Home";
import "../src/lab.css";

export type EffectsContext = {
  toggleWindow: (id: string) => void;
  isWindowOpen: (id: string) => boolean;
};

export type LessonView = {
  passed: boolean;
  group?: WorkspaceRibbonGroup;
  tabs?: WorkspaceRibbonTab[];
  tab?: string;
  viewport?: ReactNode;
  windows?: LessonWindow[];
  environment?: { actions: readonly EnvironmentControlAction[] };
  defaultReport?: boolean;
  hideWorkspaces?: boolean;
  run: (id: string) => string | void;
  center: (workspace: string, notice: ReactNode, go: (workspace: string) => void) => ReactNode;
  inspector: ReactNode;
  properties: ReactNode;
  appearance: ReactNode;
  transform?: ReactNode;
  effects?: ReactNode | ((ctx: EffectsContext) => ReactNode);
  code: string;
  report?: ReactNode;
};
export type { LessonWindow };
type Tool = WorkspaceRibbonGroup["tools"][number];

const WINDOWS_KEY = "aether-lab.windows.v1";
const RECENT_KEY = "aether-lab.recent.v1";
const PASSED_KEY = "aether-lab.passed.v1";
const CATALOG = "networks-catalog";
const VIEWER = "networks-open";
const STUDENT_WS = "student-workspace";

const loadJsonObj = <T,>(key: string): Record<string, T> => {
  try {
    const v = JSON.parse(localStorage.getItem(key) ?? "{}");
    return v && typeof v === "object" && !Array.isArray(v) ? v : {};
  } catch {
    return {};
  }
};

const withVariants = (c: Tool): Tool[] => [c, ...(c.variants ?? []).filter(v => v.id !== c.id)];

/** 14 First-class Interactive Simulators, Games & Dataset Benchmarks across every AI domain. */
export const DEMOS: readonly HomeDemo[] = [
  {
    id: "nn-4",
    label: "Build & Train a Network Studio",
    icon: "bolt",
    category: "Live Training",
    summary: "Build 1–3 layer networks and train them live on Spiral, Circles, XOR, or custom painted points using Float32, BitNet b1.58, Tri-Band, or 0-BP Local PC — saves straight to your Student Workspace!",
    networks: ["Float32 MLP", "BitNet b1.58", "JR-Tri-Band", "Local PC (0-BP)"],
  },
  {
    id: "car-1",
    label: "AI Self-Driving Car Racetrack",
    icon: "target",
    category: "Vehicle Control",
    summary: "5-ray Lidar S-curve racetrack with traffic cones & wet-road slip. Compare Hand-PID, Float32 MLP, 19-Neuron Trinary Worm, and Pure-UP Foveal Conv drivers in real time.",
    networks: ["Pure-UP Foveal", "19n Trinary Worm", "Float32 MLP", "Hand PID"],
  },
  {
    id: "ind-4",
    label: "Diffusion Image Generation Studio",
    icon: "image",
    category: "Generative AI",
    summary: "Add forward Gaussian noise (t=0→20) and run step-by-step Reverse Score Denoising (t=20→0) to generate crisp Star, Rocket, Heart, and Digit images from pure static.",
    networks: ["Reverse Score Denoiser", "DDPM Schedule"],
  },
  {
    id: "ind-3",
    label: "Mini-Chatbot & Transformer Attention",
    icon: "brain",
    category: "Language & LLMs",
    summary: "Type prompts, inspect live Q·K token-to-token attention arcs, compare Softmax O(T²) KV-cache RAM vs. Sliding ReLU² O(W), and watch 6/6 Aux-Free MoE experts route tokens.",
    networks: ["Pure-UP ScaleLM", "Softmax Transformer", "Aux-Free 6-MoE"],
  },
  {
    id: "ind-7",
    label: "Audio STT & Formant TTS Studio",
    icon: "pulse",
    category: "Speech & Audio",
    summary: "Synthesize audible F1/F2/F3 formant speech in your browser, inject room noise, and watch Mel-spectrogram Speech-to-Text (STT) decode spoken commands.",
    networks: ["Formant TTS Synth", "Mel-Spectrogram STT"],
  },
  {
    id: "nn-plc",
    label: "Industrial PLC vs. Neural Safety Gates",
    icon: "grid-3",
    category: "PLC & Logic",
    summary: "Virtual factory tank, pump, heater, conveyor, and E-Stop interlock. Compare ladder AND/OR/NOT/SR-Latch logic and Kleene {-1,0,+1} wire-break safety against naive binary gates.",
    networks: ["Kleene Safety UP", "PLC SR-Latch", "Binary Gate"],
  },
  {
    id: "perceptron-pid",
    label: "Virtual PID vs. Neural Controller Lab",
    icon: "waveform",
    category: "Control Systems",
    summary: "Stabilize a Drone Hover, Inverted Cart-Pole, or Thermal Oven under wind gusts & 2.2× sudden mass drops using tunable Kp/Ki/Kd PID vs. a 3-arm JR-Tri-PID Universal Perceptron.",
    networks: ["JR-Tri-PID (3-Arm Cap)", "Classic Kp/Ki/Kd PID"],
  },
  {
    id: "ind-6",
    label: "JEPA World Model (Ball + Snow)",
    icon: "layers",
    category: "World Models",
    summary: "Track a physics ball rolling behind an occluder wall while random snow falls. Watch a raw Pixel Predictor choke on snow while JEPA tracks abstract latent physics cleanly.",
    networks: ["JEPA Latent Predictor", "Raw Pixel Predictor"],
  },
  {
    id: "demo-classify",
    label: "Image Classification (CIFAR / MNIST)",
    icon: "image",
    category: "Vision Benchmark",
    summary: "Test real Float32 & 1.58-bit BitNet ConvNets on official CIFAR-10 RGB, Fashion-MNIST, and MNIST held-out images with Eye-Tracker scanning.",
    networks: ["BitNet b1.58 ConvNet", "Float32 2D ConvNet", "Cortical Column"],
  },
  {
    id: "demo-segment",
    label: "Image Pixel Segmentation (U-Net)",
    icon: "surface-region",
    category: "Dense Vision",
    summary: "Real 2D Convolutional U-Nets (Float32 & BitNet b1.58) segmenting held-out Oxford-IIIT Pet photographs side-by-side.",
    networks: ["BitNet b1.58 U-Net", "Float32 2D U-Net"],
  },
  {
    id: "demo-maze",
    label: "Maze Navigation & Spatial CTM",
    icon: "grid-3",
    category: "Spatial Planning",
    summary: "Procedural 9×9, 13×13, and 17×17 mazes plus Tolman's 3-path detour. Watch Trinary CTM z_i·z_j sync waves prune dead ends zero-shot.",
    networks: ["JR-Tri-CTM", "5-Region Brain", "ConvGRU", "1-Tick CNN"],
  },
  {
    id: "brain-5",
    label: "All 9 Human Senses & 0.13ms Reflex",
    icon: "cpu",
    category: "9-Sense Robotics",
    summary: "Interactive 9-Sensor Robot Workbench (Sight, Hearing, Touch+Slip, Gas Smell, Taste, IMU Balance, Joint Proprioception, 62°C Temp, & Pain) with Thalamic Gate & Spinal Reflex.",
    networks: ["CompleteNineSenseCortexUP", "ThalamicGateUP", "SpinalReflexArcUP"],
  },
  {
    id: "brain-6",
    label: "0 dB Full-Duplex & Stranger Arcade",
    icon: "pulse",
    category: "Full-Duplex Omni",
    summary: "Playable 12×12 orb arcade: brain speaks out loud, subtracts its own 0 dB voice (96.7%), blocks Tick-20 stranger spoofs via Concept-Bell VAE, & arrests speech on barge-in.",
    networks: ["VocalMotor + DuplexAudio", "MultimodalIdentityBells"],
  },
  {
    id: "demo-ttt",
    label: "Tic-Tac-Toe Dual Net Self-Play",
    icon: "target",
    category: "Self-Play Game",
    summary: "Watch Net X (Float32) vs Net O (BitNet b1.58) co-evolve from random weights over thousands of games, then step onto the board to challenge either network.",
    networks: ["Network X (Float32)", "Network O (BitNet b1.58)"],
  },
  {
    id: "demo-benchmarks",
    label: "Master Benchmarks & Scoreboard",
    icon: "chart-bars",
    category: "Master Ledger",
    summary: "Explore every verified benchmark across Neural Networks Playground, from 67k BLiMP and Imagenette to 9-Sense Pure UP, Cerebellar 2.4× Payload, and MLX 74.3 Hz @ 1.48B.",
    networks: ["UniversalOmniBrain", "GrowingBrain (34 Reg)", "StandardBrain v4"],
  },
];

export const COURSES = ALL_COURSES;

export const OPEN: readonly string[] = Array.from(
  new Set([
    ...DEMOS.map(d => d.id),
    ...ALL_COURSE_LESSON_IDS,
  ]),
);

const ALL_VALID = new Set([...OPEN, CATALOG, VIEWER, STUDENT_WS]);

const HOSTED = typeof document !== "undefined" && document.querySelector('meta[name="aether-app"]') !== null;
const IDENTITY = HOSTED ? { id: "lab", name: "Aether Lab" } : { id: "lab", name: "Aether Lab", homeUrl: "#", launcher: false };
const UNAVAILABLE = HOSTED ? undefined : { comments: "Needs Aether Studio" };

const lessonInAddress = () => {
  if (typeof location === "undefined") return null;
  const id = location.hash.match(/^#lesson=([^&]+)/)?.[1];
  return id && ALL_VALID.has(id) ? id : null;
};

function useActiveLesson(
  id: string,
  workspace: string,
  preset: string | null,
  passedMap: Record<string, boolean>,
  onLaunchDemo: (demoId: DemoTargetId, presetKey?: string) => void,
  onOpenFileViewer: () => void,
  onOpenLesson: (targetId: string, preset?: string | null) => void,
  onImportPassed: (ids: string[]) => void,
): LessonView {
  switch (id) {
    case "demo-maze": return useMazeDemo(preset ?? undefined);
    case "demo-classify": return useClassifyDemo(preset ?? undefined);
    case "demo-segment": return useSegmentDemo(preset ?? undefined);
    case "demo-ttt": return useTicTacToeDemo();
    case "demo-benchmarks": return useBenchmarksDemo(targetId => onOpenLesson(targetId));
    case CATALOG: return useNetworksCatalogView(preset, onLaunchDemo, onOpenFileViewer);
    case VIEWER: return useModelViewer(preset);
    case STUDENT_WS:
      return useStudentWorkspaceView({
        courses: COURSES,
        passed: passedMap,
        onOpen: onOpenLesson,
        onOpenStudio: savedId => onOpenLesson("nn-4", savedId ?? null),
        onLaunchDemo,
        onInspectSaved: savedId => onOpenLesson(VIEWER, savedId),
        onPassedLessonsChange: onImportPassed,
      });
    default: {
      const fromCourse = resolveCourseLesson(id, {
        workspace,
        preset,
        onLaunchDemo,
        onOpenFileViewer,
        onOpenLesson: targetId => onOpenLesson(targetId),
      });
      return fromCourse ?? useNeuronLesson();
    }
  }
}

function ActiveWorkspace({
  lessonID,
  preset,
  layout,
  onLayoutChange,
  panelState,
  onPanelStateChange,
  passedMap,
  onMarkPassed,
  onImportPassed,
  places,
  onPlace,
  onOpen,
  onOpenHome,
  onLaunchDemo,
}: {
  lessonID: string;
  preset: string | null;
  layout: LayoutPreset;
  onLayoutChange: (l: LayoutPreset) => void;
  panelState: WorkspacePanelState;
  onPanelStateChange: (next: WorkspacePanelState) => void;
  passedMap: Record<string, boolean>;
  onMarkPassed: (id: string) => void;
  onImportPassed: (ids: string[]) => void;
  places: Record<string, WindowPlace>;
  onPlace: (key: string, patch: WindowPlace) => void;
  onOpen: (id: string, preset?: string | null) => void;
  onOpenHome: () => void;
  onLaunchDemo: (demoId: DemoTargetId, presetKey?: string) => void;
}) {
  const [workspace, setWorkspace] = useState("learn");
  const [notice, setNotice] = useState("");
  const [tabID, setTabID] = useState<string | null>(null);
  const [reserve, setReserve] = useState(0);

  const lesson = useActiveLesson(
    lessonID,
    workspace,
    preset,
    passedMap,
    onLaunchDemo,
    () => onOpen(VIEWER),
    onOpen,
    onImportPassed,
  );
  const [bottomTab, setBottomTab] = useState<"code" | "report" | null>(() => (lesson.defaultReport && lesson.report ? "report" : null));

  useEffect(() => {
    if (lesson.passed && !passedMap[lessonID]) onMarkPassed(lessonID);
  }, [lesson.passed, lessonID, passedMap, onMarkPassed]);

  const wanted = lesson.tab;
  useEffect(() => { setTabID(wanted ?? null); }, [wanted]);

  const demo = DEMOS.find(d => d.id === lessonID);
  const course = COURSES.find(c => c.lessons.some(l => l.id === lessonID));
  const courseEpisode = course ? course.lessons.findIndex(l => l.id === lessonID) + 1 : 0;
  const openIdx = OPEN.indexOf(lessonID);
  const isPassed = Boolean(lesson.passed || passedMap[lessonID]);

  const docName =
    lessonID === CATALOG ? "Networks Library"
      : lessonID === VIEWER ? "Open a Network File"
        : lessonID === STUDENT_WS ? "Student Workspace"
          : demo && !course ? `Demo · ${demo.label}`
            : course?.label ?? "Aether Lab";

  const docBadge =
    lessonID === CATALOG ? "Architecture Catalog"
      : lessonID === VIEWER ? "Network Viewer"
        : lessonID === STUDENT_WS ? "~/Documents Portfolio"
          : demo && !course ? `${demo.category}${isPassed ? " · Passed" : ""}`
            : course ? `Episode ${courseEpisode} of ${course.lessons.length}${isPassed ? " · Passed" : ""}`
              : "Workspace";

  const wins = lesson.windows ?? [];
  const placeOf = (id: string): WindowPlace => places[`${lessonID}/${id}`] ?? {};
  const place = (id: string, patch: WindowPlace) => onPlace(`${lessonID}/${id}`, patch);
  const isOpen = (w: LessonWindow) => !w.unavailable && (placeOf(w.id).open ?? w.open ?? false);
  const isWindowOpen = (id: string) => {
    const w = wins.find(v => v.id === id);
    return w ? isOpen(w) : false;
  };
  const toggleWindow = (id: string) => {
    const w = wins.find(v => v.id === id);
    if (w && !w.unavailable) place(w.id, { open: !isOpen(w) });
  };

  const show: WorkspaceRibbonGroup = {
    id: "show",
    label: "Show",
    tools: [
      { id: "code", label: "Code", icon: <AetherIcon name="code" />, active: bottomTab === "code" },
      ...(lesson.report ? [{ id: "report", label: "Measured results", icon: <AetherIcon name="chart-bars" />, active: bottomTab === "report" }] : []),
      { id: "open-student-ws", label: "Student Workspace", icon: <AetherIcon name="folder" />, active: lessonID === STUDENT_WS },
    ],
  };
  const tidy = (g: WorkspaceRibbonGroup): WorkspaceRibbonGroup => ({
    ...g,
    tools: g.tools.map(c => (c.disabled || !c.disabledReason ? c : { ...c, disabledReason: undefined })),
  });
  const windowTools: WorkspaceRibbonGroup = {
    id: "windows",
    label: "Windows",
    tools: wins.map(w => ({
      id: `window:${w.id}`,
      label: `${w.title}`,
      icon: w.icon ?? <AetherIcon name="windows" />,
      active: isOpen(w),
      disabled: !!w.unavailable,
      disabledReason: w.unavailable,
    })),
  };

  const given: WorkspaceRibbonTab[] = lesson.tabs ?? [
    { id: "tools", label: demo?.label ?? course?.label ?? "Tools", groups: lesson.group ? [lesson.group] : [] },
  ];
  const withView: WorkspaceRibbonTab[] = given.some(t => t.id === "view") ? given : [...given, { id: "view", label: "View", groups: [] }];
  const own: WorkspaceRibbonTab[] = withView
    .map(t => (t.id === "view" ? { ...t, groups: [...t.groups, ...(wins.length ? [windowTools] : []), show] } : t))
    .map(t => ({ ...t, groups: t.groups.map(tidy) }));

  const navTab: WorkspaceRibbonTab = {
    id: "lesson",
    label: demo && !course ? "Demo" : "Lesson",
    groups: [
      {
        id: "navigate",
        label: "Navigate",
        tools: [
          { id: "prev", label: "Previous item", icon: <AetherIcon name="chevron-left" />, disabled: openIdx <= 0, disabledReason: openIdx === 0 ? "This is the first open item." : "Pick a demo or lesson from the sidebar." },
          { id: "next", label: "Next item", icon: <AetherIcon name="chevron-right" />, disabled: openIdx < 0 || openIdx >= OPEN.length - 1, disabledReason: openIdx < 0 ? "Pick a demo or lesson from the sidebar." : "This is the last open item." },
        ],
      },
      { id: "prove", label: "Check", tools: [{ id: "check", label: "Run check", icon: <AetherIcon name="check" /> }] },
    ],
  };

  const tabs: WorkspaceRibbonTab[] = [navTab, ...own];
  const activeTab = tabs.some(t => t.id === tabID) ? tabID! : own[0].id;

  const seen = new Set<string>();
  const tools = tabs
    .flatMap(t => t.groups.flatMap(g => g.tools.flatMap(withVariants).map(c => ({ id: c.id, label: c.label, icon: c.icon, category: `${t.label} · ${g.label}` }))))
    .filter(c => !seen.has(c.id) && seen.add(c.id));

  const trayOf = (c: Tool) => ({ id: c.id, label: c.label, icon: c.icon, disabled: c.disabled, ...(c.active === undefined ? {} : { pressed: c.active }) });
  const trayTools = [...((own.find(t => t.id === wanted) ?? own[0]).groups[0]?.tools ?? []), navTab.groups[1].tools[0]].map(trayOf);
  const trayToggles = [
    ...own.filter(t => t.id === "view").flatMap(t => t.groups.filter(g => g.id !== "show").flatMap(g => g.tools.filter(c => c.active !== undefined))).map(trayOf),
    ...(lesson.report ? [{ id: "report", label: "Measured results", icon: <AetherIcon name="chart-bars" />, pressed: bottomTab === "report" }] : []),
    { id: "code", label: "Code", icon: <AetherIcon name="code" />, pressed: bottomTab === "code" },
  ];

  const run = (id: string) => {
    if (id === "open-student-ws") { onOpen(STUDENT_WS); return; }
    if (id === "code" || id === "report") { setBottomTab(t => (t === id ? null : id)); return; }
    if (id.startsWith("window:")) { toggleWindow(id.slice(7)); return; }
    if (id === "prev" || id === "next") {
      const target = OPEN[openIdx + (id === "next" ? 1 : -1)];
      if (target) onOpen(target);
      return;
    }
    const said = lesson.run(id);
    if (said !== undefined) setNotice(said);
  };

  const effectsContent: ReactNode =
    typeof lesson.effects === "function"
      ? lesson.effects({ toggleWindow, isWindowOpen })
      : lesson.effects ?? (wins.length > 0 || lesson.report ? (
          <div className="rp-panel">
            <div className="rp-tab-head">Analytics &amp; Windows</div>
            <div className="demo-win-list">
              {wins.map(w => (
                <button key={w.id} type="button" className="demo-win-btn" data-open={isOpen(w)} disabled={!!w.unavailable} onClick={() => toggleWindow(w.id)}>
                  <span>{w.icon ?? <AetherIcon name="windows" />} {w.title}</span>
                  <small>{w.unavailable ? "Locked" : isOpen(w) ? "Open" : "Show"}</small>
                </button>
              ))}
              {lesson.report && (
                <button type="button" className="demo-win-btn" data-open={bottomTab === "report"} onClick={() => setBottomTab(t => (t === "report" ? null : "report"))}>
                  <span><AetherIcon name="chart-bars" /> Measured results table</span>
                  <small>{bottomTab === "report" ? "Open" : "Show"}</small>
                </button>
              )}
            </div>
          </div>
        ) : (
          <p className="lab-note">Open a network benchmark demo (Mazes, Classification, or Segmentation) for confusion matrices, IoU bars, and sparsity diagnostics.</p>
        ));

  const transformContent: ReactNode = lesson.transform ?? (
    <p className="lab-note">Layer zoom &amp; topology explorer is active in the Network Simulators and the Networks Library Inspector.</p>
  );

  const workspaces = lesson.hideWorkspaces
    ? [{ id: "learn", label: "Explore", icon: <AetherIcon name="layers" /> }]
    : [
        { id: "learn", label: demo && !course ? "Test" : "Learn", icon: <AetherIcon name={demo && !course ? "gauge" : "book"} /> },
        { id: "sandbox", label: "Sandbox", icon: <AetherIcon name="grid-dots" /> },
        { id: "challenge", label: "Challenge", icon: <AetherIcon name="flag" /> },
      ];

  const openLeftDrawer = (drawerId: "coursework" | "networks") => {
    const other = drawerId === "coursework" ? "networks" : "coursework";
    onPanelStateChange({
      ...panelState,
      [other]: { placement: "hidden" },
      [drawerId]: { placement: "docked" },
    });
  };

  return (
    <LabShell
      className="lab"
      unavailable={UNAVAILABLE}
      application={IDENTITY}
      documentName={docName}
      documentState={<span className="lab-state">{docBadge}</span>}
      commands={tools}
      onCommand={run}
      layout={layout}
      onLayoutChange={onLayoutChange}
      panelState={panelState}
      onPanelStateChange={onPanelStateChange}
      sidebarSizing={{ width: 244, minWidth: 204, maxWidth: 420, minCenterWidth: 420 }}
      toolbar={{
        workspaces,
        workspaceID: lesson.hideWorkspaces ? "learn" : workspace,
        onWorkspaceSelect: setWorkspace,
        activeTabID: activeTab,
        onTabSelect: setTabID,
        onCommand: run,
        tabs,
      }}
      tree={{
        title: "Lesson Outline",
        icon: <AetherIcon name="list-tree" />,
        content: (
          <LessonOutlinePanel
            title={docName}
            course={course}
            demo={demo}
            activeId={lessonID}
            workspace={workspace}
            hideWorkspaces={lesson.hideWorkspaces}
            isDemo={Boolean(demo && !course)}
            isPassed={isPassed}
            passed={passedMap}
            lessonTabs={lesson.tabs}
            lessonGroup={lesson.group}
            windows={wins}
            isWindowOpen={isWindowOpen}
            hasReport={Boolean(lesson.report)}
            bottomTab={bottomTab}
            onSelectWorkspace={setWorkspace}
            onRunTool={run}
            onToggleWindow={toggleWindow}
            onToggleBottom={tab => setBottomTab(t => (t === tab ? null : tab))}
            onOpenLesson={id => onOpen(id)}
            onOpenCourseworkTab={() => openLeftDrawer("coursework")}
            onOpenNetworksTab={() => openLeftDrawer("networks")}
          />
        ),
      }}
      coursework={
        <CourseworkPanel
          courses={COURSES}
          demos={DEMOS}
          activeId={lessonID}
          passed={passedMap}
          onOpen={id => onOpen(id)}
          onOpenHome={onOpenHome}
        />
      }
      networks={
        <NetworksDrawerPanel
          onCreateNetwork={() => onOpen("nn-4")}
          onOpenCatalog={() => onOpen(CATALOG)}
          onOpenFileViewer={() => onOpen(VIEWER)}
          onInspectNetwork={netId => onOpen(CATALOG, netId)}
          onLaunchDemo={onLaunchDemo}
          onInspectSaved={id => onOpen(VIEWER, id)}
          onReloadStudio={id => onOpen("nn-4", id)}
        />
      }
      advisor={
        <AssistantPanel
          title="Tutor"
          heading="Tutor"
          layout="agent"
          detail={docName}
          status="No AI provider connected"
          disabled
          messages={[]}
        />
      }
      objectTabs={{
        inspector: lesson.inspector,
        properties: lesson.properties,
        appearance: lesson.appearance,
        transform: transformContent,
        effects: effectsContent,
      }}
      centerTray={{ onAction: run, tools: trayTools, toggles: trayToggles }}
      environment={lesson.environment ? { actions: lesson.environment.actions, onSelect: run } : undefined}
      bottom={
        bottomTab && (bottomTab === "code" || lesson.report) ? (
          <BottomPanel
            ariaLabel="Bottom editors"
            activeID={bottomTab}
            onSelect={id => setBottomTab(id as "code" | "report")}
            onCollapsedChange={c => { if (c) setBottomTab(null); }}
            tabs={[
              ...(lesson.report ? [{ id: "report", label: "Measured results", icon: <AetherIcon name="chart-bars" />, content: <div className="lab-report">{lesson.report}</div> }] : []),
              { id: "code", label: "Code", icon: <AetherIcon name="code" />, content: <pre className="lab-code">{lesson.code}</pre> },
            ]}
          />
        ) : undefined
      }
    >
      <div className="lab-stage" style={{ "--lab-windows-reserve": `${wins.length ? reserve : 0}px` } as CSSProperties}>
        {lesson.viewport && <div className="lab-viewport-layer" key={lessonID}>{lesson.viewport}</div>}
        <div className="lab-center" data-over={!!lesson.viewport}>
          {lesson.center(workspace, notice && <output aria-live="polite">{notice}</output>, setWorkspace)}
        </div>
        {wins.length > 0 && <LessonWindows key={`windows ${lessonID}`} windows={wins} placeOf={placeOf} onPlace={place} onReserve={setReserve} />}
      </div>
    </LabShell>
  );
}

/** Aether Lab Education Application Shell: 9 Courses, 14 Interactive Simulators, & Student Workspace. */
export function App() {
  useEffect(() => { document.title = "Aether Lab"; }, []);
  const [layout, setLayout] = useState<LayoutPreset>("floating");
  const [panelState, setPanelState] = useState<WorkspacePanelState>({
    tree: { placement: "docked" },
    properties: { placement: "docked" },
  });
  const [lessonID, setLessonID] = useState(() => lessonInAddress() ?? "nn-1");
  const [preset, setPreset] = useState<string | null>(null);
  const [home, setHome] = useState(() => lessonInAddress() === null);
  const [recent, setRecent] = useState<Record<string, number>>(() => loadJsonObj<number>(RECENT_KEY));
  const [passedMap, setPassedMap] = useState<Record<string, boolean>>(() => loadJsonObj<boolean>(PASSED_KEY));
  const [places, setPlaces] = useState<Record<string, WindowPlace>>(() => loadJsonObj<WindowPlace>(WINDOWS_KEY));

  useEffect(() => {
    const read = () => {
      const id = lessonInAddress();
      setHome(id === null);
      if (id) setLessonID(id);
    };
    addEventListener("hashchange", read);
    return () => removeEventListener("hashchange", read);
  }, []);

  useEffect(() => { try { localStorage.setItem(RECENT_KEY, JSON.stringify(recent)); } catch { /* ignore */ } }, [recent]);
  useEffect(() => {
    try { localStorage.setItem(PASSED_KEY, JSON.stringify(passedMap)); } catch { /* ignore */ }
    syncPassedLessonsMap(passedMap);
  }, [passedMap]);
  useEffect(() => { try { localStorage.setItem(WINDOWS_KEY, JSON.stringify(places)); } catch { /* ignore */ } }, [places]);

  const open = (id: string, nextPreset: string | null = null) => {
    if (!ALL_VALID.has(id)) return;
    setLessonID(id);
    setPreset(nextPreset);
    setHome(false);
    setRecent(was => ({ ...was, [id]: Date.now() }));
    location.hash = `lesson=${id}`;
  };

  const openDemoWithNet = (demoId: DemoTargetId, presetKey?: string) => {
    open(demoId, presetKey ?? null);
  };

  const openNetwork = (networkId: string) => {
    open(CATALOG, networkId);
  };

  const markPassed = (id: string) => {
    markWorkspaceLessonPassed(id);
    setPassedMap(was => (was[id] ? was : { ...was, [id]: true }));
  };

  const mergeImportedPassed = (ids: string[]) => {
    setPassedMap(was => {
      const next = { ...was };
      for (const id of ids) next[id] = true;
      return next;
    });
  };

  const onPlace = (key: string, patch: WindowPlace) => setPlaces(was => ({ ...was, [key]: { ...was[key], ...patch } }));

  if (home) {
    return (
      <Home
        courses={COURSES}
        demos={DEMOS}
        open={OPEN}
        passed={id => !!passedMap[id]}
        passedMap={passedMap}
        recent={recent}
        onOpen={open}
        onOpenNetwork={openNetwork}
        onOpenDemoWithNet={openDemoWithNet}
        onImportPassedLessons={mergeImportedPassed}
      />
    );
  }

  return (
    <ActiveWorkspace
      key={`${lessonID}:${preset ?? ""}`}
      lessonID={lessonID}
      preset={preset}
      layout={layout}
      onLayoutChange={setLayout}
      panelState={panelState}
      onPanelStateChange={setPanelState}
      passedMap={passedMap}
      onMarkPassed={markPassed}
      onImportPassed={mergeImportedPassed}
      places={places}
      onPlace={onPlace}
      onOpen={open}
      onOpenHome={() => { setHome(true); location.hash = ""; }}
      onLaunchDemo={openDemoWithNet}
    />
  );
}
