import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";

const tmpUserDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "brave_pdf_"));

const braveProc = spawn(
  "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
  [
    "--headless",
    "--remote-debugging-port=9223",
    `--user-data-dir=${tmpUserDataDir}`,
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
      const res = await fetch("http://127.0.0.1:9223/json/version");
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
    const versionRes = await fetch("http://127.0.0.1:9223/json/version");
    const versionData = await versionRes.json();
    const client = new CDPClient(versionData.webSocketDebuggerUrl);
    await client.connect();

    const newTabRes = await fetch("http://127.0.0.1:9223/json/new", { method: "PUT" });
    const tabData = await newTabRes.json();
    const tabClient = new CDPClient(tabData.webSocketDebuggerUrl);
    await tabClient.connect();

    await tabClient.send("Page.enable");

    const htmlPath = path.resolve(process.argv[2]);
    const pdfPath = path.resolve(process.argv[3]);

    console.log(`Navigating to file://${htmlPath}...`);
    await tabClient.send("Page.navigate", { url: `file://${htmlPath}` });
    await sleep(1500);

    console.log("Printing to PDF...");
    const pdfResult = await tabClient.send("Page.printToPDF", {
      printBackground: true,
      paperWidth: 8.27, // A4 width in inches
      paperHeight: 11.69, // A4 height in inches
      marginTop: 0.35,
      marginBottom: 0.35,
      marginLeft: 0.45,
      marginRight: 0.45,
    });

    const buffer = Buffer.from(pdfResult.data, "base64");
    fs.writeFileSync(pdfPath, buffer);
    console.log(`PDF successfully generated: ${pdfPath} (${buffer.length} bytes)`);

    tabClient.close();
    client.close();
  } finally {
    braveProc.kill("SIGKILL");
    try {
      fs.rmSync(tmpUserDataDir, { recursive: true, force: true });
    } catch {}
  }
}

main().catch((err) => {
  console.error("Error:", err);
  process.exit(1);
});
