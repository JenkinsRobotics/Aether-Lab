# Aether Lab — Student & Classroom Workspace Guide

Aether Lab is designed **standalone-first** for students, classrooms, computer labs, and Chromebooks: **100% local, zero cloud accounts required, and zero student data ever sent over the internet.**

---

## 1. Automatic OS Folder Sync (`~/Documents/Aether Lab Workspace/`)

When running the **Aether Lab Desktop App** or the standalone Python launcher (`python3 start.py`), Aether Lab automatically creates and syncs your personal workspace folder at:

```text
~/Documents/Aether Lab Workspace/
├── workspace.json                  # Student profile, lab notes, passed lesson IDs, and model index
├── models/
│   ├── <id>.aethernet.json         # Every neural network you train & save in Live Trainer
│   └── ...
└── portfolio/
    └── progress-summary.json       # Clean machine-readable summary of course progress & trained models
```

- **Live Auto-Sync:** Every time you pass a lesson, update your lab notes, or click **Save to Workspace** in **Train a Network Studio** (or any Live Trainer demo), your `.aethernet.json` weights and progress are written straight into `~/Documents/Aether Lab Workspace/`.
- **Drop-In Starter Models:** Teachers can distribute `.aethernet.json` files (like the two starter networks in [`models/`](./models/)) — dropping any `<id>.aethernet.json` file into `~/Documents/Aether Lab Workspace/models/` makes it appear automatically in Aether Lab.
- **Custom Location (School IT / Network Drives):** Set `AETHER_STUDENT_WORKSPACE=/path/to/student/folder` before launching Aether Lab Desktop or `python3 start.py` to redirect auto-save to a mounted student home directory or USB drive.

---

## 2. Shared School Computers, Web Hosting & Chromebooks (`.aether-workspace.json`)

When Aether Lab is opened from a static web server (GitHub Pages, school intranet, LMS, or Chromebook browser) where no local loopback server is running, it seamlessly falls back to browser `localStorage` with zero errors.

On shared classroom computers where browser storage may be cleared between periods:

1. Open **Student Workspace** inside Aether Lab.
2. At the end of class, click **Export `.aether-workspace.json` Bundle** to save a single portable file containing your student profile, lab notes, passed lessons, and all trained neural networks (Save to Google Drive, USB stick, or school network share).
3. Next class — on any computer — click **Import `.aether-workspace.json` Bundle** to restore everything right where you left off.
4. To turn in an assignment, click **Download Teacher Grading Report (`.md`)** for a formatted Markdown report of completed courses, lab notes, and trained network benchmarks (architecture, weight regime, epochs, accuracy, and loss).

---

## 3. Included Starter Networks (`student-workspace/models/`)

This folder includes two real, pre-trained Aether Lab networks (`format: "aether-lab-json-v1"`) ready to inspect in **Open a Network File** or reload into **Train a Network Studio**:

| File | Architecture | Weight Regime | Learning Rule | Dataset | Accuracy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`models/starter-xor-bitnet.aethernet.json`](./models/starter-xor-bitnet.aethernet.json) | `2 → 8 → 1` | `bitnet-b158` (`{-1, 0, +1}`) | `adam` | XOR | `100.0%` (`loss 0.0128`) |
| [`models/starter-spiral-mlp.aethernet.json`](./models/starter-spiral-mlp.aethernet.json) | `2 → 12 → 12 → 1` | `float32` | `adam` | Intertwined Spiral | `100.0%` (`loss 0.0320`) |
