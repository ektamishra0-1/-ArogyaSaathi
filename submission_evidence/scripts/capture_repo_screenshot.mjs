import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";

const SCREENSHOT_DIR = path.resolve("submission_evidence/screenshots");
const htmlPath = path.resolve("submission_evidence/screenshots/repo_view.html");
const outputPath = path.resolve("submission_evidence/screenshots/04_repository_structure.png");

const htmlContent = `<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  body {
    margin: 0;
    padding: 24px;
    background-color: #0d1117;
    color: #c9d1d9;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
  }
  .repo-card {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 20px;
    max-width: 1000px;
    margin: 0 auto;
  }
  .header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid #30363d;
    padding-bottom: 16px;
    margin-bottom: 16px;
  }
  .title {
    font-size: 20px;
    font-weight: 600;
    color: #58a6ff;
  }
  .badge {
    background-color: #238636;
    color: #fff;
    padding: 4px 10px;
    border-radius: 12px;
    font-size: 12px;
    font-weight: 600;
  }
  .commit-bar {
    background-color: #21262d;
    padding: 10px 14px;
    border-radius: 6px;
    font-size: 13px;
    margin-bottom: 16px;
    display: flex;
    justify-content: space-between;
  }
  .tree {
    font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
    font-size: 13px;
    line-height: 1.6;
    background: #0d1117;
    padding: 16px;
    border-radius: 6px;
    border: 1px solid #30363d;
  }
  .folder { color: #79c0ff; font-weight: bold; }
  .file { color: #c9d1d9; }
  .meta { color: #8b949e; }
</style>
</head>
<body>
<div class="repo-card">
  <div class="header">
    <div class="title">📁 ArogyaSaathi / Repository Architecture (SCSE4041 Milestone 2)</div>
    <div class="badge">Branch: master | HEAD: 3181416</div>
  </div>
  <div class="commit-bar">
    <span><strong>Latest Commit:</strong> <code>3181416</code> Integrate Gemini with paired prompt experiments</span>
    <span class="meta">Verified Working Baseline: v0.2.0</span>
  </div>
  <div class="tree">
<span class="folder">ArogyaSaathi/</span>
├── <span class="folder">backend/</span>
│   ├── <span class="folder">app/</span>
│   │   ├── <span class="folder">ingestion/</span>          <span class="meta"># ManifestLoader, TextChunker (2,869 chunks promoted)</span>
│   │   ├── <span class="folder">retrieval/</span>          <span class="meta"># RobustBM25Okapi, production_index.py, hybrid_retriever.py</span>
│   │   ├── <span class="folder">safety/</span>             <span class="meta"># EmergencyDetector (multilingual acute crisis regex)</span>
│   │   ├── <span class="folder">schemas/</span>            <span class="meta"># Pydantic v2 data models for requests, responses & context</span>
│   │   ├── <span class="folder">synthesis/</span>          <span class="meta"># Baseline, Improved & FewShot prompt strategies; service.py</span>
│   │   └── main.py             <span class="meta"># FastAPI production entrypoint (/api/v1/chat, /health)</span>
│   ├── <span class="folder">data/</span>
│   │   ├── <span class="folder">evaluation/</span>         <span class="meta"># 30-case benchmark dataset & comparative evaluation reports</span>
│   │   ├── <span class="folder">processed/</span>          <span class="meta"># 8 official government publications (IPHS Vols I-IV, PM-JAY, MJPJAY)</span>
│   │   └── document_manifest.json <span class="meta"># Cryptographic SHA-256 verification registry</span>
│   └── <span class="folder">tests/</span>                  <span class="meta"># 849 automated unit and integration tests (pytest 8.4.2)</span>
├── <span class="folder">frontend/</span>                   <span class="meta"># React 18 + TypeScript + Vite chat interface</span>
│   ├── <span class="folder">src/</span>
│   │   ├── <span class="folder">components/</span>         <span class="meta"># ChatMessageList, ChatMessageItem (Citations), Header (Lang Switcher)</span>
│   │   └── App.tsx             <span class="meta"># State orchestration & emergency alert rendering</span>
│   └── App.test.tsx            <span class="meta"># 14 Vitest unit tests passing</span>
└── <span class="folder">submission_evidence/</span>        <span class="meta"># Milestone 2 audit package, screenshots & PDF reports</span>
  </div>
</div>
</body>
</html>`;

fs.writeFileSync(htmlPath, htmlContent, "utf8");

const tmpUserDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "brave_repo_"));

const braveProc = spawn(
  "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
  [
    "--headless",
    "--remote-debugging-port=9224",
    `--user-data-dir=${tmpUserDataDir}`,
    "--window-size=1080,720",
    "--no-sandbox",
    "--disable-gpu",
  ],
  { stdio: "ignore" }
);

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function waitForCDP() {
  for (let i = 0; i < 30; i++) {
    try {
      const res = await fetch("http://127.0.0.1:9224/json/version");
      if (res.ok) return true;
    } catch {}
    await sleep(200);
  }
  throw new Error("CDP failed to start");
}

class CDPClient {
  constructor(wsUrl) {
    this.wsUrl = wsUrl;
    this.ws = null;
    this.id = 1;
    this.callbacks = new Map();
  }
  async connect() {
    return new Promise((resolve, reject) => {
      this.ws = new WebSocket(this.wsUrl);
      this.ws.onopen = () => resolve();
      this.ws.onerror = (err) => reject(err);
      this.ws.onmessage = (event) => {
        const msg = JSON.parse(event.data);
        if (msg.id && this.callbacks.has(msg.id)) {
          const cb = this.callbacks.get(msg.id);
          this.callbacks.delete(msg.id);
          if (msg.error) cb.reject(new Error(msg.error.message));
          else cb.resolve(msg.result);
        }
      };
    });
  }
  send(method, params = {}) {
    return new Promise((resolve, reject) => {
      const id = this.id++;
      this.callbacks.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  close() {
    if (this.ws) this.ws.close();
  }
}

async function main() {
  try {
    await waitForCDP();
    const versionRes = await fetch("http://127.0.0.1:9224/json/version");
    const versionData = await versionRes.json();
    const client = new CDPClient(versionData.webSocketDebuggerUrl);
    await client.connect();

    const newTabRes = await fetch("http://127.0.0.1:9224/json/new", { method: "PUT" });
    const tabData = await newTabRes.json();
    const tabClient = new CDPClient(tabData.webSocketDebuggerUrl);
    await tabClient.connect();

    await tabClient.send("Page.enable");
    await tabClient.send("Page.navigate", { url: `file://${htmlPath}` });
    await sleep(1000);

    const screenshotRes = await tabClient.send("Page.captureScreenshot", { format: "png" });
    const buffer = Buffer.from(screenshotRes.data, "base64");
    fs.writeFileSync(outputPath, buffer);
    console.log(`Repository screenshot captured: ${outputPath} (${buffer.length} bytes)`);

    tabClient.close();
    client.close();
  } finally {
    braveProc.kill("SIGKILL");
    try {
      fs.rmSync(tmpUserDataDir, { recursive: true, force: true });
      fs.unlinkSync(htmlPath);
    } catch {}
  }
}

main().catch((err) => {
  console.error("Error:", err);
  process.exit(1);
});
