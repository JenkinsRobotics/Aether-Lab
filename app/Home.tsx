import { useState } from "react";
import {
  AetherIcon, ApplicationFileTable, ApplicationHomeFrame, ApplicationListHeading, ApplicationSidebar, ApplicationUpdates, Button,
  type AetherIconName, type ApplicationUpdate,
} from "@aether/ui";
import { NETWORK_CATALOG, type DemoTargetId } from "../src/networks/catalog";
import { NetworksBrowser } from "../src/networks/NetworksCatalogView";
import { useSavedModels } from "../src/train/savedModels";
import { StudentWorkspaceView } from "../src/workspace/StudentWorkspaceView";
import "../src/home.css";

export type HomeCourse = {
  id: string;
  label: string;
  icon: string;
  summary?: string;
  lessons: readonly { id: string; label: string; interactiveType?: string }[];
};

export type HomeDemo = {
  id: DemoTargetId;
  label: string;
  icon: AetherIconName;
  category: string;
  summary: string;
  networks: string[];
};

type Row = { id: string; name: string; icon: React.ReactNode; date: React.ReactNode; owner: React.ReactNode; series: string; status: string };

const UPDATES: (Omit<ApplicationUpdate, "artwork"> & { icon: AetherIconName })[] = [
  { id: "full-curriculum", title: "9 Self-Contained Courses · 66 Video-Ready Interactive Episodes", description: "Step-by-step progression from 1 Neuron & PLC Logic → Classic AI (AlexNet, RNN, Chatbots, Diffusion, JEPA, STT/TTS) → Pure Universal Perceptrons & PID → 9-Sense Bilateral UniversalOmniBrain.", status: "Available", icon: "brain" },
  { id: "student-workspace", title: "Student Workspace & School Portfolio (~/Documents Sync)", description: "Auto-saves student-trained neural networks, lab notes, and course progress directly to ~/Documents/Aether Lab Workspace (plus portable .aether-workspace.json classroom bundles & teacher grading reports).", status: "Available", icon: "folder" },
  { id: "simulators", title: "14 Interactive Simulators, Games & Live Network Arenas", description: "Test AI Self-Driving Cars, Reverse Diffusion Denoising, Industrial PLC Safety Tanks, Drone/Cart-Pole PID, JEPA Snow Physics, 9-Sensor Spinal Reflexes, and 0 dB Full-Duplex Speech.", status: "Available", icon: "bolt" },
  { id: "networks", title: `Networks Library (${NETWORK_CATALOG.length} Architectures · Simple → 142B Omni)`, description: "Inspect every architecture from a 3-param Perceptron, AlexNet/ResNet, Diffusion, and JEPA to Aux-Free MoE, Looped CoT, and the 99%-trinary UniversalOmniBrain.", status: "Available", icon: "layers" },
];

/** School-ready Aether Lab Home: Home, Student Workspace, Interactive Demos, Networks Library, and 9 Self-Contained Courses. */
export function Home({
  courses,
  demos,
  open,
  passed,
  passedMap,
  recent,
  onOpen,
  onOpenNetwork,
  onOpenDemoWithNet,
  onImportPassedLessons,
}: {
  courses: readonly HomeCourse[];
  demos: readonly HomeDemo[];
  open: readonly string[];
  passed: (id: string) => boolean;
  passedMap?: Record<string, boolean>;
  recent: Record<string, number>;
  onOpen: (id: string, preset?: string | null) => void;
  onOpenNetwork: (networkId: string) => void;
  onOpenDemoWithNet: (demoId: DemoTargetId, presetKey?: string) => void;
  onImportPassedLessons?: (ids: string[]) => void;
}) {
  const [view, setView] = useState("home"); // "home" | "workspace" | "demos" | "networks" | course id
  const savedModels = useSavedModels();
  const course = courses.find(c => c.id === view);

  const rowOf = (seriesLabel: string, l: { id: string; label: string }): Row => ({
    id: l.id,
    name: l.label,
    icon: <AetherIcon name={!open.includes(l.id) ? "lock" : passed(l.id) ? "check" : "play"} />,
    series: seriesLabel,
    status: !open.includes(l.id) ? "Not built yet" : passed(l.id) ? "Passed" : recent[l.id] ? "Started" : "New",
    date: recent[l.id] ? new Date(recent[l.id]).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" }) : "—",
    owner: null,
  });

  const seenIds = new Set<string>();
  const all = [
    ...demos.map(d => rowOf("Demos", { id: d.id, label: d.label })),
    ...courses.flatMap(c => c.lessons.map(l => rowOf(c.label, l))),
  ].filter(r => !seenIds.has(r.id) && seenIds.add(r.id));
  const rows = course
    ? course.lessons.map(l => rowOf(course.label, l))
    : all.filter(r => recent[r.id]).sort((a, b) => recent[b.id] - recent[a.id]).slice(0, 10);

  const go = (row: Row) => { if (open.includes(row.id)) onOpen(row.id); };
  const next = (c: HomeCourse) => c.lessons.find(l => open.includes(l.id) && !passed(l.id)) ?? c.lessons.find(l => open.includes(l.id));

  return (
    <ApplicationHomeFrame design="studio" layout="sidebar" className="lab-home">
      <ApplicationSidebar
        variant="captioned"
        id="lab-home"
        name="Aether Lab"
        settings
        sections={[
          {
            id: "library",
            title: "Explore",
            items: [
              { id: "home", label: "Home", icon: "home", current: view === "home", onSelect: () => setView("home") },
              { id: "workspace", label: "Student Workspace", icon: "folder", current: view === "workspace", onSelect: () => setView("workspace"), badge: `${savedModels.length}` },
              { id: "demos", label: "Demos · Simulators", icon: "grid-3", current: view === "demos", onSelect: () => setView("demos"), badge: `${demos.length}` },
              { id: "networks", label: "Networks Library", icon: "layers", current: view === "networks", onSelect: () => setView("networks"), badge: `${NETWORK_CATALOG.length}` },
            ],
          },
          {
            id: "series",
            title: "Courses (Self-Contained)",
            items: courses.map(c => ({
              id: c.id,
              label: c.label,
              icon: c.icon as AetherIconName,
              current: view === c.id,
              onSelect: () => setView(c.id),
              badge: `${c.lessons.filter(l => passed(l.id)).length}/${c.lessons.length}`,
            })),
          },
        ]}
      />
      <main className="lab-home-main">
        {view === "home" && (
          <>
            <ApplicationUpdates
              name="Aether Lab · Education Edition"
              description="Interactive neural network courses, virtual engineering simulators, and student model workspace — runs standalone on school & personal computers."
              artwork={<img className="lab-home-art" src="./icons/studio.png" alt="" />}
              updates={UPDATES.map(({ icon, ...u }) => ({ ...u, artwork: <AetherIcon name={icon} /> }))}
            />

            <section className="lab-home-start" aria-label="Learning courses">
              <h2>9 Progressive Courses <small>Every episode pairs a clear concept with its own playable simulator or game</small></h2>
              <div>
                {courses.map(c => {
                  const l = next(c);
                  return (
                    <button key={c.id} type="button" onClick={() => setView(c.id)} title={c.summary ?? c.label}>
                      <AetherIcon name={c.icon as AetherIconName} />
                      <span>
                        <strong>{c.label}</strong>
                        <small>{l ? `Next: ${l.label}` : `${c.lessons.length} episodes`}</small>
                      </span>
                    </button>
                  );
                })}
                <button type="button" onClick={() => setView("workspace")}>
                  <AetherIcon name="folder" />
                  <span>
                    <strong>Student Workspace</strong>
                    <small>{savedModels.length} saved networks · ~/Documents sync &amp; portfolio</small>
                  </span>
                </button>
              </div>
            </section>

            <section className="lab-home-start" aria-label="Interactive network demos">
              <h2>Interactive Simulators, Games &amp; Benchmarks <small>Test classic &amp; Pure-UP networks head-to-head</small></h2>
              <div>
                {demos.slice(0, 8).map(d => (
                  <button key={d.id} type="button" onClick={() => onOpen(d.id)}>
                    <AetherIcon name={d.icon} />
                    <span>
                      <strong>{d.label}</strong>
                      <small>{d.category} · {d.networks.length} networks</small>
                    </span>
                  </button>
                ))}
                <button type="button" onClick={() => setView("demos")}>
                  <AetherIcon name="grid-3" />
                  <span>
                    <strong>All {demos.length} Simulators &amp; Demos</strong>
                    <small>AI Car · Diffusion · PLC · PID · STT/TTS · 9-Sense Omni</small>
                  </span>
                </button>
                <button type="button" onClick={() => setView("networks")}>
                  <AetherIcon name="layers" />
                  <span>
                    <strong>Networks Library</strong>
                    <small>{NETWORK_CATALOG.length} architectures · Tile &amp; List views</small>
                  </span>
                </button>
              </div>
            </section>

            <ApplicationListHeading>Recently opened</ApplicationListHeading>
            {rows.length ? (
              <ApplicationFileTable
                label="Recently opened"
                rows={rows}
                selectedIds={new Set()}
                onSelect={go}
                onOpen={go}
                columns={[
                  { id: "series", label: "Section", render: r => r.series, secondary: true },
                  { id: "status", label: "Status", render: r => r.status },
                  { id: "date", label: "Opened", render: r => r.date, secondary: true },
                ]}
              />
            ) : (
              <p className="lab-home-empty">Lessons and simulators you open appear here.</p>
            )}
          </>
        )}

        {view === "workspace" && (
          <StudentWorkspaceView
            courses={courses}
            passed={passedMap ?? passed}
            onOpen={onOpen}
            onOpenStudio={id => onOpen("nn-4", id ?? null)}
            onLaunchDemo={onOpenDemoWithNet}
            onInspectSaved={id => onOpen("networks-open", id)}
            onPassedLessonsChange={onImportPassedLessons}
          />
        )}

        {view === "demos" && (
          <>
            <ApplicationListHeading description="Interactive virtual simulators, games, and real dataset benchmarks comparing classic Float32 models against Pure Universal Perceptrons.">
              Demos · Virtual Simulators, Games &amp; Network Tests
            </ApplicationListHeading>
            <div className="lab-demo-grid">
              {demos.map(d => (
                <article key={d.id} className="lab-demo-card">
                  <div className="lab-demo-card-head">
                    <h3><AetherIcon name={d.icon} /> {d.label}</h3>
                    <span className="net-tier" data-tier="trinary">{d.category}</span>
                  </div>
                  <p>{d.summary}</p>
                  <div className="lab-demo-tags">
                    {d.networks.map(n => <span key={n}>{n}</span>)}
                  </div>
                  <div className="lab-demo-foot">
                    <Button primary onClick={() => onOpen(d.id)}>Launch Simulator</Button>
                  </div>
                </article>
              ))}
            </div>
          </>
        )}

        {view === "networks" && (
          <>
            <ApplicationListHeading description="From a 3-parameter threshold neuron, AlexNet, Diffusion, and JEPA to Aux-Free MoE, Looped CoT, and the 9-Sense Bilateral UniversalOmniBrain.">
              Networks Library
            </ApplicationListHeading>
            <NetworksBrowser
              onInspect={onOpenNetwork}
              onLaunchDemo={onOpenDemoWithNet}
              onOpenFile={() => onOpen("networks-open")}
            />
          </>
        )}

        {course && (
          <>
            <ApplicationListHeading description={course.summary ?? `${course.lessons.filter(l => open.includes(l.id)).length} of ${course.lessons.length} interactive episodes ready.`}>
              {course.label}
            </ApplicationListHeading>
            <ApplicationFileTable
              label={course.label}
              rows={rows}
              selectedIds={new Set()}
              onSelect={go}
              onOpen={go}
              columns={[
                { id: "series", label: "Course", render: r => r.series, secondary: true },
                { id: "status", label: "Status", render: r => r.status },
                { id: "date", label: "Opened", render: r => r.date, secondary: true },
              ]}
            />
          </>
        )}
      </main>
    </ApplicationHomeFrame>
  );
}
