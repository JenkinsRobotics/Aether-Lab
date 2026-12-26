# Aether Lab — Application Shell (`app/`)

This directory holds the top-level **Aether Lab Education Application Shell**:

- `main.tsx` — Browser & Electron entry point mounted by `index.html`.
- `App.tsx` — Main workspace shell (`LabShell`), top ribbon, `Learn / Sandbox / Challenge` workspaces, floating analytics windows, and dynamic course/simulator router.
- `Home.tsx` — School-ready Home Dashboard organizing:
  1. **Student Workspace** (`~/Documents/Aether Lab Workspace` live sync + `.aether-workspace.json` classroom bundles & teacher grading reports)
  2. **9 Self-Contained Courses (`courses/01..09/`)** — 66 video-ready interactive episodes
  3. **15 Interactive Simulators, Games & Benchmarks**
  4. **28-Architecture Networks Library**
