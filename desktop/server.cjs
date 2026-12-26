const http = require('node:http');
const fs = require('node:fs/promises');
const path = require('node:path');

const mime = {
  '.html': 'text/html',
  '.js': 'text/javascript',
  '.css': 'text/css',
  '.wasm': 'application/wasm',
  '.json': 'application/json',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.ico': 'image/x-icon',
  '.woff2': 'font/woff2',
  '.txt': 'text/plain',
};

const MAX_WORKSPACE_BYTES = 4 * 1024 * 1024; // 4 MB cap
const SAFE_ID_RE = /^[a-zA-Z0-9_-]{1,64}$/;
const VALID_TASKS = new Set(['2d-studio', 'classify', 'segment', 'maze']);

function isPlainObject(v) {
  return Boolean(v && typeof v === 'object' && !Array.isArray(v));
}

function isValidAetherNet(data) {
  return (
    isPlainObject(data) &&
    data.format === 'aether-lab-json-v1' &&
    typeof data.name === 'string' &&
    data.name.length <= 200 &&
    Array.isArray(data.sizes) &&
    data.sizes.length >= 2 &&
    data.sizes.every(n => typeof n === 'number' && Number.isFinite(n) && n >= 1) &&
    Array.isArray(data.layers)
  );
}

async function ensureWorkspaceDirs(wsRoot) {
  const modelsDir = path.join(wsRoot, 'models');
  const portfolioDir = path.join(wsRoot, 'portfolio');
  await fs.mkdir(modelsDir, { recursive: true });
  await fs.mkdir(portfolioDir, { recursive: true });
  return { modelsDir, portfolioDir };
}

function readBodyLimited(request, maxBytes) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let total = 0;
    let tooLarge = false;
    request.on('data', chunk => {
      total += chunk.length;
      if (total > maxBytes) {
        tooLarge = true;
        chunks.length = 0;
        // Stop buffering; if absurdly huge (> 16 MB), destroy socket, otherwise let request finish so client receives clean 413
        if (total > maxBytes * 4) {
          const err = new Error('Payload too large.');
          err.statusCode = 413;
          request.destroy(err);
        }
        return;
      }
      chunks.push(chunk);
    });
    request.on('end', () => {
      if (tooLarge) {
        const err = new Error('Payload too large.');
        err.statusCode = 413;
        reject(err);
        return;
      }
      resolve(Buffer.concat(chunks).toString('utf8'));
    });
    request.on('error', reject);
  });
}

async function readWorkspaceFromDisk(wsRoot) {
  const { modelsDir } = await ensureWorkspaceDirs(wsRoot);
  const wsFile = path.join(wsRoot, 'workspace.json');
  let meta = {};
  try {
    const raw = await fs.readFile(wsFile, 'utf8');
    const parsed = JSON.parse(raw);
    if (isPlainObject(parsed)) meta = parsed;
  } catch {
    meta = {};
  }

  const profileRaw = isPlainObject(meta.profile) ? meta.profile : {};
  const profile = {
    studentName: typeof profileRaw.studentName === 'string' ? profileRaw.studentName.slice(0, 200) : '',
    schoolOrClass: typeof profileRaw.schoolOrClass === 'string' ? profileRaw.schoolOrClass.slice(0, 200) : '',
    notes: typeof profileRaw.notes === 'string' ? profileRaw.notes.slice(0, 50000) : '',
  };

  const passedLessons = Array.isArray(meta.passedLessons)
    ? meta.passedLessons.filter(id => typeof id === 'string' && SAFE_ID_RE.test(id))
    : [];

  const indexById = new Map();
  if (Array.isArray(meta.modelsIndex)) {
    for (const item of meta.modelsIndex) {
      if (isPlainObject(item) && typeof item.id === 'string' && SAFE_ID_RE.test(item.id)) {
        indexById.set(item.id, item);
      }
    }
  }

  const entries = await fs.readdir(modelsDir, { withFileTypes: true }).catch(() => []);
  const savedModels = [];
  for (const entry of entries) {
    if (!entry.isFile() || !entry.name.endsWith('.aethernet.json')) continue;
    const id = entry.name.slice(0, -'.aethernet.json'.length);
    if (!SAFE_ID_RE.test(id)) continue;
    const fullPath = path.resolve(modelsDir, entry.name);
    if (!fullPath.startsWith(modelsDir + path.sep)) continue;
    try {
      const rawModel = JSON.parse(await fs.readFile(fullPath, 'utf8'));
      if (!isValidAetherNet(rawModel)) continue;
      const stat = await fs.stat(fullPath);
      const indexed = indexById.get(id);
      const task = indexed && VALID_TASKS.has(indexed.task) ? indexed.task : '2d-studio';
      savedModels.push({
        id,
        savedAt: indexed && typeof indexed.savedAt === 'number' ? indexed.savedAt : Math.round(stat.mtimeMs),
        task,
        ...(indexed && typeof indexed.dataset === 'string' ? { dataset: indexed.dataset.slice(0, 64) } : {}),
        data: rawModel,
      });
    } catch {
      // Skip malformed JSON file
    }
  }
  savedModels.sort((a, b) => b.savedAt - a.savedAt);

  return {
    format: 'aether-student-workspace-v1',
    workspacePath: wsRoot,
    updatedAt: typeof meta.updatedAt === 'number' ? meta.updatedAt : Date.now(),
    profile,
    passedLessons,
    savedModels,
  };
}

async function writeWorkspaceToDisk(wsRoot, payload) {
  if (!isPlainObject(payload)) {
    const err = new Error('Workspace body must be a JSON object.');
    err.statusCode = 400;
    throw err;
  }

  const profileIn = isPlainObject(payload.profile) ? payload.profile : {};
  if (
    (profileIn.studentName !== undefined && typeof profileIn.studentName !== 'string') ||
    (profileIn.schoolOrClass !== undefined && typeof profileIn.schoolOrClass !== 'string') ||
    (profileIn.notes !== undefined && typeof profileIn.notes !== 'string')
  ) {
    const err = new Error('Invalid profile fields.');
    err.statusCode = 400;
    throw err;
  }
  const profile = {
    studentName: (profileIn.studentName || '').slice(0, 200),
    schoolOrClass: (profileIn.schoolOrClass || '').slice(0, 200),
    notes: (profileIn.notes || '').slice(0, 50000),
  };

  const rawPassed = payload.passedLessons === undefined ? [] : payload.passedLessons;
  if (!Array.isArray(rawPassed) || rawPassed.length > 500 || !rawPassed.every(id => typeof id === 'string' && SAFE_ID_RE.test(id))) {
    const err = new Error('Invalid passedLessons list.');
    err.statusCode = 400;
    throw err;
  }
  const passedLessons = Array.from(new Set(rawPassed));

  const rawModels = payload.savedModels === undefined ? [] : payload.savedModels;
  if (!Array.isArray(rawModels) || rawModels.length > 64) {
    const err = new Error('Invalid savedModels list.');
    err.statusCode = 400;
    throw err;
  }

  const { modelsDir, portfolioDir } = await ensureWorkspaceDirs(wsRoot);
  const validatedModels = [];
  for (const m of rawModels) {
    if (!isPlainObject(m) || typeof m.id !== 'string' || !SAFE_ID_RE.test(m.id)) {
      const err = new Error('Invalid or unsafe model id.');
      err.statusCode = 400;
      throw err;
    }
    const targetFile = path.resolve(modelsDir, `${m.id}.aethernet.json`);
    if (!targetFile.startsWith(modelsDir + path.sep)) {
      const err = new Error('Invalid model path.');
      err.statusCode = 400;
      throw err;
    }
    if (!isValidAetherNet(m.data)) {
      const err = new Error(`Invalid AetherNet payload for model ${m.id}.`);
      err.statusCode = 400;
      throw err;
    }
    const task = VALID_TASKS.has(m.task) ? m.task : '2d-studio';
    const dataset = typeof m.dataset === 'string' && SAFE_ID_RE.test(m.dataset) ? m.dataset : undefined;
    const savedAt = typeof m.savedAt === 'number' && Number.isFinite(m.savedAt) ? m.savedAt : Date.now();
    validatedModels.push({ id: m.id, savedAt, task, dataset, data: m.data, targetFile });
  }

  const updatedAt = Date.now();
  const keepFiles = new Set(validatedModels.map(m => `${m.id}.aethernet.json`));

  for (const m of validatedModels) {
    await fs.writeFile(m.targetFile, JSON.stringify(m.data, null, 2) + '\n', 'utf8');
  }

  if (payload.savedModels !== undefined) {
    const existing = await fs.readdir(modelsDir, { withFileTypes: true }).catch(() => []);
    for (const entry of existing) {
      if (entry.isFile() && entry.name.endsWith('.aethernet.json') && !keepFiles.has(entry.name)) {
        const stalePath = path.resolve(modelsDir, entry.name);
        if (stalePath.startsWith(modelsDir + path.sep)) {
          await fs.unlink(stalePath).catch(() => {});
        }
      }
    }
  }

  const wsDoc = {
    format: 'aether-student-workspace-v1',
    updatedAt,
    profile,
    passedLessons,
    modelsIndex: validatedModels.map(({ id, savedAt, task, dataset }) => ({
      id,
      savedAt,
      task,
      ...(dataset ? { dataset } : {}),
    })),
  };
  await fs.writeFile(path.join(wsRoot, 'workspace.json'), JSON.stringify(wsDoc, null, 2) + '\n', 'utf8');

  const summaryDoc = {
    format: 'aether-portfolio-summary-v1',
    generatedAt: new Date(updatedAt).toISOString(),
    studentName: profile.studentName,
    schoolOrClass: profile.schoolOrClass,
    notes: profile.notes,
    passedCount: passedLessons.length,
    passedLessons,
    savedModelCount: validatedModels.length,
    models: validatedModels.map(m => ({
      id: m.id,
      name: m.data.name,
      sizes: m.data.sizes,
      regime: m.data.regime,
      activation: m.data.activation,
      rule: m.data.rule,
      epoch: m.data.epoch,
      accuracy: m.data.accuracy,
      loss: m.data.loss,
      task: m.task,
      ...(m.dataset ? { dataset: m.dataset } : {}),
      savedAt: m.savedAt,
    })),
    ...(Array.isArray(payload.coursesSummary) ? { coursesSummary: payload.coursesSummary.slice(0, 32) } : {}),
  };
  await fs.writeFile(path.join(portfolioDir, 'progress-summary.json'), JSON.stringify(summaryDoc, null, 2) + '\n', 'utf8');

  return {
    ok: true,
    workspacePath: wsRoot,
    savedModelsCount: validatedModels.length,
    passedCount: passedLessons.length,
    updatedAt,
  };
}

/**
 * Serves the built app to the desktop window over loopback.
 * Strictly read-only when `workspaceDir` is null/omitted.
 * When `workspaceDir` is provided, serves same-origin Student Workspace sync under `/workspace-api/*`.
 */
async function startServer({ root, port = 0, workspaceDir = null } = {}) {
  const wsRoot = workspaceDir ? path.resolve(workspaceDir) : null;
  if (wsRoot) {
    await ensureWorkspaceDirs(wsRoot);
  }

  let origin;
  const server = http.createServer(async (request, response) => {
    const reply = (status, text) => {
      response.writeHead(status, { 'Content-Type': 'text/plain', 'X-Content-Type-Options': 'nosniff' });
      response.end(text);
    };
    const replyJson = (status, obj) => {
      response.writeHead(status, {
        'Content-Type': 'application/json; charset=utf-8',
        'X-Content-Type-Options': 'nosniff',
        'Cache-Control': 'no-store',
      });
      response.end(JSON.stringify(obj));
    };

    if (request.headers.host !== new URL(origin).host || request.headers['sec-fetch-site'] === 'cross-site') {
      return reply(403, 'Only the desktop window can use this.');
    }
    if (request.headers.origin && request.headers.origin !== origin) {
      return reply(403, 'Cross-origin request refused.');
    }

    let pathname;
    try {
      pathname = decodeURIComponent(new URL(request.url, origin).pathname);
    } catch {
      return reply(400, 'Malformed request URL.');
    }

    if (wsRoot && (pathname === '/workspace-api/info' || pathname === '/workspace-api/workspace')) {
      if (pathname === '/workspace-api/info') {
        if (!['GET', 'HEAD'].includes(request.method)) return reply(405, 'Method not allowed.');
        if (request.method === 'HEAD') {
          response.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8', 'X-Content-Type-Options': 'nosniff' });
          return response.end();
        }
        return replyJson(200, { enabled: true, workspacePath: wsRoot, mode: 'documents-folder' });
      }

      if (pathname === '/workspace-api/workspace') {
        if (request.method === 'GET' || request.method === 'HEAD') {
          try {
            const state = await readWorkspaceFromDisk(wsRoot);
            if (request.method === 'HEAD') {
              response.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8', 'X-Content-Type-Options': 'nosniff' });
              return response.end();
            }
            return replyJson(200, state);
          } catch {
            return reply(500, 'Unable to read student workspace.');
          }
        }
        if (request.method === 'POST') {
          const declaredLen = Number(request.headers['content-length'] || 0);
          if (declaredLen > MAX_WORKSPACE_BYTES) {
            request.resume();
            return reply(413, 'Payload too large.');
          }
          let rawBody;
          try {
            rawBody = await readBodyLimited(request, MAX_WORKSPACE_BYTES);
          } catch (err) {
            return reply(err.statusCode || 400, err.message || 'Invalid request body.');
          }
          let parsed;
          try {
            parsed = JSON.parse(rawBody);
          } catch {
            return reply(400, 'Malformed JSON.');
          }
          try {
            const result = await writeWorkspaceToDisk(wsRoot, parsed);
            return replyJson(200, result);
          } catch (err) {
            return reply(err.statusCode || 500, err.message || 'Unable to write student workspace.');
          }
        }
        return reply(405, 'Method not allowed.');
      }
    }

    if (!['GET', 'HEAD'].includes(request.method)) return reply(405, 'Method not allowed.');
    try {
      const relative = pathname.replace(/^\/+/, '') || 'index.html';
      const file = path.resolve(root, relative);
      if (!file.startsWith(path.resolve(root) + path.sep)) return reply(403, 'Invalid path.');
      const contents = await fs.readFile(file);
      response.writeHead(200, {
        'Content-Type': mime[path.extname(file)] || 'application/octet-stream',
        'X-Content-Type-Options': 'nosniff',
        'Cache-Control': 'no-cache',
      });
      response.end(request.method === 'HEAD' ? undefined : contents);
    } catch (error) {
      reply(error.code === 'ENOENT' ? 404 : 400, 'Unable to read this file.');
    }
  });

  // the remembered port may be taken by something else: fall back to any free one
  const listen = p =>
    new Promise((resolve, reject) => {
      server.once('error', reject);
      server.listen(p, '127.0.0.1', () => {
        server.off('error', reject);
        resolve();
      });
    });
  try {
    await listen(port);
  } catch {
    await listen(0);
  }
  origin = `http://127.0.0.1:${server.address().port}`;
  return { origin, close: () => server.close() };
}

module.exports = { startServer, readWorkspaceFromDisk, writeWorkspaceToDisk };
