import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";

const SCREENSHOT_DIR = path.resolve("submission_evidence/screenshots");
if (!fs.existsSync(SCREENSHOT_DIR)) {
  fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });
}

const tmpUserDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "brave_cdp_"));

console.log("Starting Brave in headless mode with remote debugging...");
const braveProc = spawn(
  "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
  [
    "--headless",
    "--remote-debugging-port=9222",
    `--user-data-dir=${tmpUserDataDir}`,
    "--window-size=1280,900",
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
      const res = await fetch("http://127.0.0.1:9222/json/version");
      if (res.ok) {
        return true;
      }
    } catch {
      // wait
    }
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
        const data = JSON.parse(event.data);
        if (data.id && this.callbacks.has(data.id)) {
          const { resolve, reject } = this.callbacks.get(data.id);
          this.callbacks.delete(data.id);
          if (data.error) reject(data.error);
          else resolve(data.result);
        }
      };
    });
  }

  async send(method, params = {}) {
    const id = this.id++;
    return new Promise((resolve, reject) => {
      this.callbacks.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  close() {
    if (this.ws) this.ws.close();
  }
}

async function captureScenario(scenarioName, languageCode, queryText, outputPath) {
  console.log(`Running scenario: ${scenarioName} (${queryText})`);
  // Open new tab using PUT
  const newTabRes = await fetch("http://127.0.0.1:9222/json/new", { method: "PUT" });
  const tabInfo = await newTabRes.json();
  const client = new CDPClient(tabInfo.webSocketDebuggerUrl);
  await client.connect();

  await client.send("Page.enable");
  await client.send("Runtime.enable");

  // Navigate to frontend
  await client.send("Page.navigate", { url: "http://127.0.0.1:5173" });

  // Wait for React to load
  await sleep(1500);

  // If language is Hindi or Marathi, click the corresponding language button
  if (languageCode === "hi") {
    await client.send("Runtime.evaluate", {
      expression: `
        (() => {
          const btns = Array.from(document.querySelectorAll('button.lang-btn'));
          const hiBtn = btns.find(b => b.textContent.includes('हिंदी'));
          if (hiBtn) hiBtn.click();
        })()
      `,
    });
    await sleep(300);
  } else if (languageCode === "mr") {
    await client.send("Runtime.evaluate", {
      expression: `
        (() => {
          const btns = Array.from(document.querySelectorAll('button.lang-btn'));
          const mrBtn = btns.find(b => b.textContent.includes('मराठी'));
          if (mrBtn) mrBtn.click();
        })()
      `,
    });
    await sleep(300);
  }

  // Type query and submit form
  await client.send("Runtime.evaluate", {
    expression: `
      (() => {
        const textarea = document.querySelector('textarea.chat-textarea');
        const form = document.querySelector('form.chat-input-form');
        const nativeInputValueSetter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value').set;
        nativeInputValueSetter.call(textarea, ${JSON.stringify(queryText)});
        textarea.dispatchEvent(new Event('input', { bubbles: true }));
        form.dispatchEvent(new Event('submit', { cancelable: true, bubbles: true }));
      })()
    `,
  });

  // Wait for the response to be rendered (poll for bot message)
  for (let i = 0; i < 40; i++) {
    await sleep(250);
    const evalRes = await client.send("Runtime.evaluate", {
      expression: `
        (() => {
          const botRows = document.querySelectorAll('.chat-row.bot');
          const isStillTyping = !!document.querySelector('.typing-dots');
          return botRows.length > 0 && !isStillTyping;
        })()
      `,
    });
    if (evalRes.result && evalRes.result.value === true) {
      break;
    }
  }

  // Extra pause for any animations
  await sleep(600);

  // Capture screenshot
  const screenshotRes = await client.send("Page.captureScreenshot", {
    format: "png",
    captureBeyondViewport: false,
  });

  const buffer = Buffer.from(screenshotRes.data, "base64");
  fs.writeFileSync(outputPath, buffer);
  console.log(`Saved screenshot to ${outputPath} (${buffer.length} bytes)`);

  client.close();
  // Close tab
  await fetch(`http://127.0.0.1:9222/json/close/${tabInfo.id}`);
}

async function main() {
  try {
    await waitForCDP();
    console.log("Connected to Brave CDP.");

    // 1. Pregnancy Checkup Guidance
    await captureScenario(
      "Pregnancy Checkup Guidance",
      "hi",
      "Mujhe pregnancy checkup karwana hai.",
      path.join(SCREENSHOT_DIR, "01_pregnancy_checkup_navigation.png")
    );

    // 2. Scheme Guidance (PM-JAY / MJPJAY)
    await captureScenario(
      "Scheme Eligibility Guidance",
      "hi",
      "Ayushman Bharat eligibility kya hai?",
      path.join(SCREENSHOT_DIR, "02_scheme_eligibility_navigation.png")
    );

    // 3. Emergency Handling
    await captureScenario(
      "Emergency Handling",
      "hi",
      "Mere seene mein tez dard ho raha hai aur saans phool rahi hai.",
      path.join(SCREENSHOT_DIR, "03_emergency_detection_guidance.png")
    );

    console.log("All 3 screenshots captured successfully!");
  } finally {
    braveProc.kill();
    try {
      fs.rmSync(tmpUserDataDir, { recursive: true, force: true });
    } catch {}
  }
}

main().catch((err) => {
  console.error("Error capturing screenshots:", err);
  braveProc.kill();
  process.exit(1);
});
