const test = require('node:test');
const assert = require('node:assert');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { startServer } = require('./server.cjs');

test('serves the app, refuses writes, paths outside the app and other hosts', async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'lab-'));
  fs.writeFileSync(path.join(root, 'index.html'), '<p>lab</p>');
  const { origin, close } = await startServer({ root });
  try {
    assert.equal(await (await fetch(origin + '/')).text(), '<p>lab</p>');
    assert.equal((await fetch(origin + '/missing.js')).status, 404);
    assert.equal((await fetch(origin + '/', { method: 'POST' })).status, 405);
    assert.notEqual((await fetch(origin + '/%2e%2e/%2e%2e/etc/passwd')).status, 200);
    assert.equal((await fetch(origin + '/', { headers: { 'sec-fetch-site': 'cross-site' } })).status, 403);
  } finally { close(); fs.rmSync(root, { recursive: true }); }
});

test('syncs student workspace to workspaceDir while enforcing same-origin, traversal, size, and static read-only guards', async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'lab-app-'));
  const workspaceDir = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'lab-ws-')), 'Aether Lab Workspace');
  fs.writeFileSync(path.join(root, 'index.html'), '<p>school-lab</p>');

  const { origin, close } = await startServer({ root, workspaceDir });
  try {
    // Directories created on startup
    assert.equal(fs.existsSync(path.join(workspaceDir, 'models')), true);
    assert.equal(fs.existsSync(path.join(workspaceDir, 'portfolio')), true);

    // Static root remains strictly read-only (`POST /` -> 405)
    assert.equal((await fetch(origin + '/', { method: 'POST' })).status, 405);

    // Info endpoint reports enabled workspace path
    const infoRes = await fetch(origin + '/workspace-api/info');
    assert.equal(infoRes.status, 200);
    const info = await infoRes.json();
    assert.equal(info.enabled, true);
    assert.equal(info.workspacePath, path.resolve(workspaceDir));
    assert.equal(info.mode, 'documents-folder');

    // Valid POST /workspace-api/workspace writes workspace.json, models/<id>.aethernet.json, and portfolio/progress-summary.json
    const sampleModel = {
      format: 'aether-lab-json-v1',
      name: 'XOR BitNet Starter',
      sizes: [2, 4, 1],
      regime: 'bitnet-b158',
      activation: 'tanh',
      rule: 'adam',
      epoch: 120,
      accuracy: 0.98,
      loss: 0.04,
      layers: [
        { weights: [[1, -1], [-1, 1], [1, 1], [-1, -1]], bias: [-0.5, -0.5, 0.5, -0.5] },
        { weights: [[1, 1, -1, -1]], bias: [-0.2] },
      ],
    };

    const postRes = await fetch(origin + '/workspace-api/workspace', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        profile: {
          studentName: 'Ada Lovelace',
          schoolOrClass: 'AP CS · Period 3',
          notes: 'BitNet b1.58 matched Float32 on XOR with ternary weights!',
        },
        passedLessons: ['nn-1', 'nn-3', 'perceptron-1'],
        savedModels: [
          {
            id: 'm-xor-bitnet-01',
            savedAt: 1732441234000,
            task: '2d-studio',
            dataset: 'xor',
            data: sampleModel,
          },
        ],
      }),
    });
    assert.equal(postRes.status, 200);
    const postJson = await postRes.json();
    assert.equal(postJson.ok, true);
    assert.equal(postJson.savedModelsCount, 1);
    assert.equal(postJson.passedCount, 3);

    // Verify files exist on disk
    assert.equal(fs.existsSync(path.join(workspaceDir, 'workspace.json')), true);
    assert.equal(fs.existsSync(path.join(workspaceDir, 'models', 'm-xor-bitnet-01.aethernet.json')), true);
    assert.equal(fs.existsSync(path.join(workspaceDir, 'portfolio', 'progress-summary.json')), true);

    const summaryDisk = JSON.parse(fs.readFileSync(path.join(workspaceDir, 'portfolio', 'progress-summary.json'), 'utf8'));
    assert.equal(summaryDisk.studentName, 'Ada Lovelace');
    assert.equal(summaryDisk.passedCount, 3);
    assert.equal(summaryDisk.savedModelCount, 1);

    // GET /workspace-api/workspace round-trips profile, passedLessons, and savedModels from disk
    const getRes = await fetch(origin + '/workspace-api/workspace');
    assert.equal(getRes.status, 200);
    const wsState = await getRes.json();
    assert.equal(wsState.profile.studentName, 'Ada Lovelace');
    assert.equal(wsState.profile.schoolOrClass, 'AP CS · Period 3');
    assert.deepEqual(wsState.passedLessons, ['nn-1', 'nn-3', 'perceptron-1']);
    assert.equal(wsState.savedModels.length, 1);
    assert.equal(wsState.savedModels[0].id, 'm-xor-bitnet-01');
    assert.equal(wsState.savedModels[0].data.name, 'XOR BitNet Starter');

    // Cross-site requests are rejected with 403
    assert.equal(
      (await fetch(origin + '/workspace-api/workspace', { headers: { 'sec-fetch-site': 'cross-site' } })).status,
      403,
    );
    assert.equal(
      (
        await fetch(origin + '/workspace-api/workspace', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', Origin: 'https://evil.example' },
          body: '{}',
        })
      ).status,
      403,
    );

    // Path traversal in model ID is rejected with 400 and never writes outside models/
    const travRes = await fetch(origin + '/workspace-api/workspace', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        profile: { studentName: 'Test' },
        passedLessons: [],
        savedModels: [{ id: '../escaped-model', savedAt: 1, task: '2d-studio', data: sampleModel }],
      }),
    });
    assert.equal(travRes.status, 400);
    assert.equal(fs.existsSync(path.join(workspaceDir, 'escaped-model.aethernet.json')), false);

    // Oversized body (> 4 MB) is rejected with 413
    const hugeNotes = 'x'.repeat(4 * 1024 * 1024 + 2048);
    const bigRes = await fetch(origin + '/workspace-api/workspace', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ profile: { notes: hugeNotes } }),
    });
    assert.equal(bigRes.status, 413);
  } finally {
    close();
    fs.rmSync(root, { recursive: true, force: true });
    fs.rmSync(path.dirname(workspaceDir), { recursive: true, force: true });
  }
});
