# Aether Lab contributor contract

Claude Code reads this file as `CLAUDE.md` (a symlink); Codex reads it as `AGENTS.md`. Edit this one file.

## Standalone first — Jonathan, 2026-11-22

Aether Lab is the first Aether app designed for a person's own computer first, and released to the community without
the rest of Aether Studio. Every Aether app must run both standalone and hosted; Lab is where that is proven.

- **One build, two places.** `npm run build` makes one `dist/` of static files with relative addresses. It runs from any
  folder of any web server, and unchanged on the Studio host. The host marks the pages it serves with
  `<meta name="aether-app">`; `src/App.tsx` reads that mark to show the host's home link and app launcher. Do not add a
  build flag or a second build for the host.
- **No Studio server needed.** Never add a runtime call to the Studio host (accounts, Drive, `/api`, `/suite`,
  `/icons`) without a fallback that works with no server. Standalone saves are ordinary local files or browser storage.
- **The app carries its own assets.** Icons, fonts, example networks and licence notices ship inside the app's build
  and release zip. Nothing the app shows may depend on a file only the Studio host serves.
- **Same framework.** Lab renders `StandardAppShell` from `@aether/ui` and takes artwork from `@aether/assets`, pinned
  in `vendor-manifest.json`. Do not copy shared widgets or icon geometry into this repository; a gap in the shared
  packages is fixed there (`../Aether-UI`, `../AetherStudio/core/assets`), then the pin moves forward.
- **Releases are built zips**, not source: `python3 tools/package-standalone.py` → `release/`. The Studio host installs
  the same `dist/` as its server copy through Studio's `dev/rebuild/app_update.py`; `aether-release.json` names it.

## Ownership

This repository owns Lab's lessons, lesson engines (`src/`), the Python episodes (`labs/`) and its packaging.
Studio (`../AetherStudio`) owns accounts, Drive, permissions, revisions and collaboration; those are optional
connections for Lab, never requirements. The neuron in `labs/neuron/` is a copy; it is developed in
`../Neural Networks Playground` and `python3 labs/neuron/sync.py --check` must pass. The Omni Brain framework in
`labs/framework/` (`universal_networks` and the Playground files it imports) is a copy too: episodes load it with
`import framework_path`, and `python3 labs/framework/sync.py --check` must pass. The Playground is the research zone;
Lab gets what has been tested there, organised into series.

## Known gaps in standalone (2026-11-22)

- The shared header asks for the app icon at the host address `/icons/<app>.png` (set in `@aether/assets`
  `branding/apps/sources.ts`). `vite.config.ts` copies the icon into `dist/icons/`, so it shows only when the app is at
  the root of its server. Lab has no icon artwork yet and shows the suite icon.
- Importing anything from `@aether/ui` pulls the whole CAD tool icon pack (about 3,460 SVG files) and nine product
  icons into the build: 36 MB of a 37 MB `dist/`, none of it used by Lab. The zip carries their licence notices in
  `licenses/`. The fix belongs in `@aether/ui` (load tool icon packs only where an app asks for them).
- `@aether/ui` and `@aether/assets` are not published (`url: null` in `vendor-manifest.json`), so only the team can
  build from source.
- The desktop app is the suite's Electron shell (`desktop/`, the same shape as Aether CAD's): one window, the built
  `dist/` served to itself on 127.0.0.1. `npm run desktop:package -- --mac --arm64` has been built and run on this
  Mac; the Intel Mac and Windows installers have **never been
  built** and have no GitHub workflow yet. Installers are ad-hoc signed, not notarised. No installer is published.
- Standalone, the tray's Comments, Version control and Files are disabled with "Needs Aether Studio"
  (`unavailable` on `StandardAppShell`); the icons stay. Do not remove them and do not fake their content.

## Verify

```sh
npm test && npm run build
python3 labs/neuron/sync.py --check
python3 labs/framework/sync.py --check
python3 tools/package-standalone.py
```

Never report a test or measurement that was not run.
