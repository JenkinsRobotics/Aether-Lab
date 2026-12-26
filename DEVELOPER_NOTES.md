# Developer notes

Read [AGENTS.md](AGENTS.md) first: it holds the rules for working on Lab.
Lab uses the shared Aether app shell (`StandardAppShell` from `@aether/ui`), like every other Aether app.

## Run from source

```sh
python3 tools/fetch-vendor.py   # restore the pinned @aether packages into vendor/
npm install
npm run dev                     # http://127.0.0.1:5190
npm test && npm run build
```

The two `@aether` packages are not published yet, so this works only on a computer that already has them.

## Run it on your own machine (standalone)

Aether Lab does not need the Aether Studio server. The build is a folder of static files with relative paths, so it
runs from any web server and from any sub-folder:

```sh
npm run serve                              # builds, then serves http://127.0.0.1:5190
python3 -m http.server 5190 -d dist        # or: any static file server pointed at dist/
```

As a desktop app in its own window (the same shell as Aether CAD's standalone app), with no browser and no server to
start:

```sh
npm run build
npm run desktop:start                      # opens the window from this folder
npm run desktop:package -- --mac --arm64   # writes build/installers/Aether-Lab-<version>-mac-arm64.dmg
```

Intel Mac is `--mac --x64` and Windows is `--win --x64`, each built on that kind of machine. See
[desktop/README.md](desktop/README.md). The app opens on its home page; the tools that need Aether Studio (Comments,
Version control, Files) keep their place in the tray, greyed out.

To hand it to someone else, `npm run build && python3 tools/package-standalone.py` writes one zip to `release/`:
the built app, a `start.py` that serves it on their own computer and opens the browser (Python 3, nothing else), and a
short README.

The same build runs inside Aether Studio: the host marks the pages it serves (`<meta name="aether-app">`), and the
header then shows the host's home link and app launcher. There is no separate hosted build. Lessons, saved networks
and progress behave the same either way.

Not standalone yet:
- **Building from source** needs the two `@aether` packages in `vendor/`, which are not published (`url: null` in
  `vendor-manifest.json`). A release for people outside the team has to ship the built `dist/`, or publish them.
- **The app icon** ships with the app (`dist/icons/`), but the shared header asks for it at an absolute address, so it
  shows only when the app is at the root of its server (as with `start.py` and `npm run serve`). Lab has no icon
  artwork of its own yet, so it shows the suite icon.

The Python episodes in `labs/` are self-contained: the neuron they use is in `labs/neuron/` (copies of the files it is
developed in; `python3 labs/neuron/sync.py --check` fails if a copy has drifted), and the digit images download to
`.mnist/` on first use. They need Python 3 with `torch` and `numpy`.

## Retrain the digit network

Lesson 2's network (784 → 16 → 16 → 10, sigmoid) is trained in PyTorch on MNIST and
stored as `src/digits/net.json`:

```sh
mkdir -p .mnist && cd .mnist && for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do curl -fLO https://storage.googleapis.com/cvdf-datasets/mnist/$f.gz; done && cd ..
python3 -m venv .venv && .venv/bin/pip install torch
.venv/bin/python tools/train-digits.py   # ~10 s on a Mac, ~94.5% test accuracy
.venv/bin/pip install onnx onnxscript && .venv/bin/python tools/export-digits.py   # example + test fixtures
```
