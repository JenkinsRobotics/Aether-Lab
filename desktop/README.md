# Standalone Aether Lab

The desktop shell packages the same `dist` build as the hosted app. It does not connect to Aether Studio, need an
account, or depend on an installed Python or Node. Progress and window places are kept in the app's own browser
storage on this computer.

Comments, Version control and Files are Studio services. Their icons stay in the side tray, greyed out, with
"Needs Aether Studio".

## Build

Build on the target platform and architecture.

```sh
python3 tools/fetch-vendor.py      # only where the vendored @aether packages are not already in vendor/
npm ci
npm run build
npm run desktop:test
npm run desktop:package -- --mac --arm64
# Intel Mac: --mac --x64, on an Intel builder
# Windows:   --win --x64, on a Windows builder
```

Outputs are in `build/installers`.

## What has been checked

- Apple Silicon Mac: built, installed to `~/Applications` and launched on the development machine (2026-11-22).
- Intel Mac and Windows: **never built or run**, and there is no GitHub workflow for them yet.
- Installers are ad-hoc signed on Mac and unsigned on Windows, not notarised, so the system will ask for approval.
  Never tell people to switch system security off.

## Publishing

Not done: there is no release or download page yet. It needs a GitHub workflow that builds the three installers (Aether
CAD's `desktop.yml` is the model) and access to the shared `@aether` packages. Test each installer on its platform, then
attach them to a release and link that release from the README.
