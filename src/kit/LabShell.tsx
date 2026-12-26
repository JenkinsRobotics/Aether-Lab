import { Fragment, useState, type ReactNode } from "react";
import {
  AetherIcon,
  CommandSearch,
  EmptyState,
  EnvironmentControl,
  FloatingToolbar,
  FloatingToolbarMenu,
  STANDARD_HEADER_PINS,
  STANDARD_OBJECT_TABS,
  StudioAppFrame,
  StudioDocumentBar,
  StudioModeButton,
  StudioWorkspace,
  WorkspaceRibbon,
  type CommandSearchCommand,
  type DocumentBarProps,
  type EnvironmentControlAction,
  type FloatingToolbarAction,
  type LayoutPreset,
  type MenuItem,
  type StandardObjectTabID,
  type WorkspacePanel,
  type WorkspacePanelState,
  type WorkspaceRibbonProps,
} from "@aether/ui";

const DEFAULT_PANELS: WorkspacePanelState = {
  tree: { placement: "docked" },
  properties: { placement: "docked" },
};

export interface LabShellProps {
  application: NonNullable<DocumentBarProps["application"]>;
  documentName: string;
  documentState?: ReactNode;
  documentMenu?: ReactNode;
  headerTrailing?: ReactNode;
  commands: readonly CommandSearchCommand[];
  onCommand: (id: string) => void;
  layout: LayoutPreset;
  onLayoutChange: (layout: LayoutPreset) => void;
  toolbar: Pick<
    WorkspaceRibbonProps,
    "workspaces" | "workspaceID" | "onWorkspaceSelect" | "tabs" | "activeTabID" | "onTabSelect" | "onCommand" | "onVariantSelect" | "moreItems"
  >;
  /** Main pinned list-tree view: in-lesson topics, structure & quick controls. */
  tree: { title: string; icon?: ReactNode; content: ReactNode };
  /** Replaces Version Control slot: Coursework navigator (all courses, topics, lessons & demos). */
  coursework: ReactNode;
  /** Replaces Files folder slot: Networks manager (create, import, browse available & saved networks). */
  networks: ReactNode;
  advisor?: ReactNode;
  unavailable?: Partial<Record<"comments" | "advisor", string>>;
  objectTabs: Record<StandardObjectTabID, ReactNode>;
  centerTray: {
    tools: readonly FloatingToolbarAction[];
    toggles?: readonly FloatingToolbarAction[];
    windowCommands?: readonly MenuItem[];
    onAction: (id: string) => void;
  };
  environment?: {
    actions: readonly EnvironmentControlAction[];
    onSelect: (id: string) => void;
  };
  bottom?: ReactNode;
  panelState?: WorkspacePanelState;
  onPanelStateChange?: (state: WorkspacePanelState) => void;
  sidebarSizing?: { width: number; minWidth: number; maxWidth: number; minCenterWidth: number };
  className?: string;
  children: ReactNode;
}

/**
 * Aether Lab application shell composed 100% from @aether/ui primitives:
 * Left tray: Comments | Tutor | Coursework (replaces Version Control) | Networks (replaces Files) | Lesson Outline (main tree).
 * Right tray: Standard 5 object tabs (Inspector, Properties, Appearance, Transform, Effects).
 */
export function LabShell(props: LabShellProps) {
  const {
    application,
    layout,
    onLayoutChange,
    toolbar,
    tree,
    coursework,
    networks,
    advisor,
    unavailable,
    objectTabs,
    centerTray,
    environment,
  } = props;

  const [ownPanels, setOwnPanels] = useState<WorkspacePanelState>(DEFAULT_PANELS);
  const panels = props.panelState ?? ownPanels;
  const setPanels = (next: WorkspacePanelState) => {
    if (!props.panelState) setOwnPanels(next);
    props.onPanelStateChange?.(next);
  };

  const treeShown = (panels.tree?.placement ?? "hidden") !== "hidden";

  const leftPanels: WorkspacePanel[] = [
    {
      id: "tree",
      title: tree.title,
      icon: tree.icon ?? <AetherIcon name="list-tree" />,
      chromeless: true,
      inToolbar: false,
      content: tree.content,
    },
    {
      id: "comments",
      title: "Comments",
      icon: <AetherIcon name="comment" />,
      inToolbar: true,
      disabled: unavailable?.comments,
      content: (
        <EmptyState
          compact
          title="Comments"
          icon={<AetherIcon name="comment" />}
          description="Connect to Aether Studio to collaborate with comments."
        />
      ),
    },
    ...(advisor
      ? [{
          id: "advisor",
          title: "Tutor",
          icon: <AetherIcon name="brain" />,
          inToolbar: true,
          disabled: unavailable?.advisor,
          content: advisor,
        } satisfies WorkspacePanel]
      : []),
    {
      id: "coursework",
      title: "Coursework",
      icon: <AetherIcon name="graduationcap" />,
      chromeless: true,
      inToolbar: true,
      content: coursework,
    },
    {
      id: "networks",
      title: "Networks",
      icon: <AetherIcon name="folder" />,
      chromeless: true,
      inToolbar: true,
      content: networks,
    },
    {
      id: "tree-toggle",
      title: "Lesson outline & controls",
      icon: <AetherIcon name="list-tree" />,
      inToolbar: true,
      content: null,
      toggle: {
        pressed: treeShown,
        onToggle: () => setPanels({ ...panels, tree: { placement: treeShown ? "hidden" : "docked" } }),
      },
    },
  ];

  const rightPanels: WorkspacePanel[] = STANDARD_OBJECT_TABS.map(tab => ({
    id: tab.id,
    title: tab.title,
    icon: <AetherIcon name={tab.icon} />,
    content: objectTabs[tab.id],
  }));

  const groups = [
    { id: "tools", label: "Tools", actions: [...centerTray.tools] },
    ...(centerTray.toggles?.length ? [{ id: "toggles", label: "Panels", separatorBefore: true, actions: [...centerTray.toggles] }] : []),
  ];

  return (
    <StudioAppFrame className={props.className} style={{ height: "100%" }}>
      <StudioDocumentBar
        application={application}
        documentName={props.documentName}
        documentState={props.documentState}
        documentMenu={props.documentMenu}
        defaultHeaderPins={[...STANDARD_HEADER_PINS]}
        trailing={props.headerTrailing}
        search={<CommandSearch commands={props.commands} onSelect={props.onCommand} registerShortcut />}
        viewControls={
          <div className="aui-studio-chrome-group">
            <StudioModeButton preset={layout} onChange={onLayoutChange} />
          </div>
        }
      />
      <StudioWorkspace
        preset={layout}
        pinnedPanels={["tree"]}
        panelState={panels}
        onPanelStateChange={setPanels}
        preservePanelContent
        sidebarSizing={props.sidebarSizing}
        style={{ flex: 1, minHeight: 0 }}
        toolPosition="top"
        toolbarSpan={layout === "docked" ? "window" : "center"}
        toolbar={
          <WorkspaceRibbon
            {...toolbar}
            variant={layout === "docked" ? "docked" : "floating"}
            workspaceLayout="column"
            appearance="glass"
            moreLabel="Tool bar options"
          />
        }
        centerTray={
          <Fragment>
            <FloatingToolbar
              variant="document"
              ariaLabel="Center icon tray"
              groups={groups}
              onAction={centerTray.onAction}
              trailing={
                centerTray.windowCommands?.length ? (
                  <FloatingToolbarMenu
                    iconOnly
                    label="More"
                    items={[...centerTray.windowCommands]}
                    onSelect={centerTray.onAction}
                  >
                    <AetherIcon name="more" />
                  </FloatingToolbarMenu>
                ) : undefined
              }
            />
            {environment && environment.actions.length > 0 && (
              <EnvironmentControl
                opens="side"
                actions={environment.actions}
                onSelect={environment.onSelect}
              />
            )}
          </Fragment>
        }
        leftPanels={leftPanels}
        rightPanels={rightPanels}
        bottom={props.bottom}
      >
        {props.children}
      </StudioWorkspace>
    </StudioAppFrame>
  );
}
