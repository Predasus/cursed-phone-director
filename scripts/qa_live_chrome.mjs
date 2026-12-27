#!/usr/bin/env node
/**
 * scripts/qa_live_chrome.mjs — v3.0 Live Browser QA Harness (zero npm deps, Node 22+ built-ins only)
 *
 * Drives headless Chrome over the DevTools Protocol against a running cursed_phone_director.py:
 *   1. Loads the WebGL2 overlay at 460x820 and collects console errors / exceptions
 *   2. Triggers a natural Act II episode -> verifies the 5-pass WebGL2 shaders compiled, the
 *      Normal+Depth `.depth/*_geo.mp4` sidecar is active and frames are rendering -> screenshot
 *   3. Jumps to Act V STORY_CLIMAX -> verifies shutter-drag step-hold + 2-frame subliminal flash,
 *      pins Live FX Rack overrides through /api/fx -> screenshots
 *   4. Opens /control -> verifies the Live FX Rack renders -> screenshot
 * Writes `qa_live_report.json` next to the screenshots. Exit code 0 = all checks passed.
 *
 * Usage:
 *   python cursed_phone_director.py --dir ./clips --channel qa_offline --port 17865
 *   node scripts/qa_live_chrome.mjs --url http://127.0.0.1:17865 --out ./docs/qa
 */

import { spawn, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import net from "node:net";

function arg(name, def) {
  const i = process.argv.indexOf("--" + name);
  return i >= 0 && process.argv[i + 1] ? process.argv[i + 1] : def;
}

const BASE = arg("url", "http://127.0.0.1:17865").replace(/\/$/, "");
const OUT = resolve(arg("out", "docs/qa"));
const WIDTH = Number(arg("width", "460"));
const HEIGHT = Number(arg("height", "820"));
const CHROME = arg("chrome", [
  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
  "/usr/bin/google-chrome", "/usr/bin/google-chrome-stable", "/usr/bin/chromium", "/usr/bin/chromium-browser",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
].find((p) => existsSync(p)) || "chrome");

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function freePort() {
  return new Promise((res) => {
    const s = net.createServer();
    s.listen(0, "127.0.0.1", () => { const p = s.address().port; s.close(() => res(p)); });
  });
}

async function api(method, path, body) {
  const res = await fetch(BASE + path, {
    method,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) throw new Error(`${method} ${path} -> HTTP ${res.status}`);
  return res.json();
}

class CDP {
  constructor(ws) {
    this.ws = ws;
    this.id = 0;
    this.pending = new Map();
    this.events = [];
    ws.addEventListener("message", (ev) => {
      const msg = JSON.parse(String(ev.data));
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(JSON.stringify(msg.error)));
        else resolve(msg.result);
      } else if (msg.method) {
        this.events.push(msg);
      }
    });
  }
  send(method, params = {}) {
    const id = ++this.id;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  async eval(expression) {
    const r = await this.send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error("eval failed: " + (r.exceptionDetails.exception?.description || r.exceptionDetails.text));
    return r.result.value;
  }
  async screenshot(path) {
    const r = await this.send("Page.captureScreenshot", { format: "png", fromSurface: true });
    writeFileSync(path, Buffer.from(r.data, "base64"));
  }
  errors() {
    const out = [];
    for (const e of this.events) {
      if (e.method === "Runtime.consoleAPICalled" && (e.params.type === "error" || e.params.type === "warning")) {
        out.push(e.params.args.map((a) => a.value ?? a.description ?? "").join(" "));
      } else if (e.method === "Runtime.exceptionThrown") {
        const d = e.params.exceptionDetails || {};
        out.push("EXCEPTION: " + (d.exception?.description || d.text || "unknown"));
      } else if (e.method === "Log.entryAdded" && (e.params.entry.level === "error" || e.params.entry.level === "warning")) {
        out.push(`LOG[${e.params.entry.source}]: ${e.params.entry.text}`);
      }
    }
    return out;
  }
}

const PAGE_PROBE = `(() => {
  const o = window.__directorOverlay;
  if (!o) return { hasOverlay: false };
  const ep = o.getEpisode();
  return {
    hasOverlay: true,
    title: document.title,
    hasEp: !!ep,
    act: ep ? ep.act : null,
    action: ep ? ep.action : null,
    blend: ep ? ep.blend : null,
    rig: ep && ep.lighting ? ep.lighting.rig : null,
    editing: ep ? ep.editing : null,
    fx: ep ? ep.fx : null,
    light: ep && ep.lighting ? { flicker: ep.lighting.flicker, mono: ep.lighting.mono, chatlight: ep.lighting.chatlight, slit: ep.lighting.slit, crush: ep.lighting.crush, skin: ep.lighting.skin } : null,
    geo: o.hasGeoSidecar(),
    stats: o.getFrameStats(),
    liveFx: o.getLiveFx(),
    catalog: (() => { const c = o.getFxCatalog(); return c ? { luts: c.luts.length, rigs: c.rigs.length, blends: c.blends.length } : null; })(),
    liveDot: !!document.querySelector('#liveDot.haunt'),
    storyCards: document.querySelectorAll('.story-card').length,
  };
})()`;

async function main() {
  mkdirSync(OUT, { recursive: true });
  const report = { started: new Date().toISOString(), base: BASE, checks: {}, consoleErrors: [], screenshots: [] };
  let chrome = null, profile = null, ws = null;

  try {
    // 0. Sanity: server must be up
    const st = await api("GET", "/api/state");
    report.serverVersion = st.version;
    report.checks.serverUp = true;

    // 1. Boot headless Chrome (GPU ANGLE d3d11 + SwiftShader fallback)
    const debugPort = await freePort();
    profile = mkdtempSync(join(tmpdir(), "cpd-qa-"));
    chrome = spawn(CHROME, [
      "--headless=new", `--remote-debugging-port=${debugPort}`, `--user-data-dir=${profile}`,
      `--window-size=${WIDTH},${HEIGHT}`, "--no-first-run", "--no-default-browser-check",
      "--autoplay-policy=no-user-gesture-required", "--mute-audio",
      "--enable-gpu", "--ignore-gpu-blocklist", "--use-angle=d3d11", "--enable-unsafe-swiftshader",
      "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
      "--disable-backgrounding-occluded-windows",
      "about:blank",
    ], { stdio: "ignore" });

    let version = null;
    for (let i = 0; i < 80 && !version; i++) {
      try { version = await (await fetch(`http://127.0.0.1:${debugPort}/json/version`)).json(); } catch { await sleep(200); }
    }
    if (!version) throw new Error("Chrome DevTools endpoint did not come up");
    report.browser = version.Browser;

    let tab = null;
    try {
      tab = await (await fetch(`http://127.0.0.1:${debugPort}/json/new?about:blank`, { method: "PUT" })).json();
    } catch {
      tab = await (await fetch(`http://127.0.0.1:${debugPort}/json/new?about:blank`)).json();
    }
    ws = new WebSocket(tab.webSocketDebuggerUrl);
    await new Promise((res, rej) => { ws.addEventListener("open", res, { once: true }); ws.addEventListener("error", rej, { once: true }); });
    const cdp = new CDP(ws);

    await cdp.send("Page.enable");
    await cdp.send("Runtime.enable");
    await cdp.send("Log.enable");
    await cdp.send("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });

    // 2. Load overlay (fresh live FX state, natural Act II episode)
    await api("POST", "/api/fx", { reset: true });
    await api("POST", "/api/set_act", { act: 2 });
    await cdp.send("Page.navigate", { url: BASE + "/?qa=1" });
    for (let i = 0; i < 60; i++) {
      const rs = await cdp.eval("document.readyState").catch(() => "");
      if (rs === "complete") break;
      await sleep(150);
    }
    await sleep(900);
    const boot = await cdp.eval("({ overlay: typeof window.__directorOverlay === 'object', title: document.title, webgl2: (() => { try { return !!document.createElement('canvas').getContext('webgl2'); } catch { return false; } })() })");
    report.checks.overlayRuntime = !!boot.overlay;
    report.checks.webgl2Available = !!boot.webgl2;

    // 3. Natural Act II episode
    const ep2 = (await api("POST", "/api/next", { action: "MODERATE_HAUNT" })).episode;
    await sleep(2700);
    const p2 = await cdp.eval(PAGE_PROBE);
    report.naturalAct2 = p2;
    report.checks.act2EpisodeLive = !!(p2.hasEp && p2.act === 2);
    report.checks.act2GeoWhenDual = ep2.deck_a.geo_url ? !!p2.geo : true;
    report.checks.act2FramesRendering = !!(p2.stats && p2.stats.frames >= 8);
    report.checks.liveFxCatalogLoaded = !!(p2.catalog && p2.catalog.luts === 8 && p2.catalog.rigs === 6 && p2.catalog.blends === 10);
    report.checks.act2NaturalHumanRig = !!(p2.light && p2.light.mono === 0);
    await cdp.screenshot(join(OUT, "qa_live_act2_natural.png"));
    report.screenshots.push("qa_live_act2_natural.png");

    // 4. Act V STORY_CLIMAX -> shutter-drag + 2-frame subliminal flash (auto muted, then manual pulse)
    await api("POST", "/api/set_act", { act: 5 });
    const ep5 = (await api("POST", "/api/next", { action: "STORY_CLIMAX" })).episode;
    await api("POST", "/api/fx", { subliminal: false }); // keep the auto insert quiet so the manual pulse is isolated
    await sleep(2300);
    const p5a = await cdp.eval(PAGE_PROBE);
    report.checks.act5ClimaxLive = !!(p5a.hasEp && p5a.act === 5 && p5a.action === "STORY_CLIMAX");
    report.checks.act5HasShutterWindow = !!(ep5.editing && ep5.editing.shutter && ep5.editing.shutter.fps >= 8);
    report.checks.act5HasSubliminalInsert = !!(ep5.editing && ep5.editing.subliminal && ep5.editing.subliminal.frames === 2);
    report.checks.act5VhsActive = !!(p5a.editing && p5a.editing.vhs > 0);

    // Manual 2-frame flash pulse from the Live FX Rack (server -> overlay within 600ms poll)
    const fBefore = p5a.stats.flashFrames;
    const pulseRes = await api("POST", "/api/fx", { fire_flash: true });
    let flashDelta = 0, statsAfterFlash = p5a.stats;
    for (let i = 0; i < 18; i++) {
      await sleep(100);
      statsAfterFlash = await cdp.eval("window.__directorOverlay.getFrameStats()");
      flashDelta = statsAfterFlash.flashFrames - fBefore;
      if (flashDelta >= 2) break;
    }
    report.checks.manualFlashPulseFires2Frames = flashDelta >= 2 && pulseRes.pulse >= 1 && statsAfterFlash.flashFramesLeft === 0;
    report.manualFlash = { before: fBefore, after: statsAfterFlash.flashFrames, delta: flashDelta, pulse: pulseRes.pulse };

    // Wait for the episode's shutter-drag window -> step-held video frames + time echo
    let statsShutter = statsAfterFlash, shutterSeen = false;
    for (let i = 0; i < 140; i++) {
      await sleep(100);
      statsShutter = await cdp.eval("window.__directorOverlay.getFrameStats()");
      if (statsShutter.shutterFrames > 0) { shutterSeen = true; break; }
    }
    report.checks.shutterDragStepHoldsVideo = !!(shutterSeen && statsShutter.holdFrames > 0);
    report.shutterStats = statsShutter;

    // Pin Live FX Rack overrides ("max film" look) and confirm the overlay receives them
    await api("POST", "/api/fx", { vhs: 0.55, grain: 0.34, weave: 0.6, halation: 0.5, crush: 0.5, skin: 0.7 });
    await sleep(1400);
    const p5b = await cdp.eval(PAGE_PROBE);
    report.liveFxApplied = p5b.liveFx;
    report.checks.liveFxOverridesReachOverlay = !!(p5b.liveFx && p5b.liveFx.vhs === 0.55 && p5b.liveFx.grain === 0.34 && p5b.liveFx.weave === 0.6);
    await cdp.screenshot(join(OUT, "qa_live_act5_climax_fx.png"));
    report.screenshots.push("qa_live_act5_climax_fx.png");

    // Restore auto state for the control console screenshot (keep the climax running)
    await api("POST", "/api/fx", { reset: true });
    await sleep(1300);
    const p5c = await cdp.eval(PAGE_PROBE);
    await cdp.screenshot(join(OUT, "qa_live_act5_auto.png"));
    report.screenshots.push("qa_live_act5_auto.png");

    // 5. Verify the in-browser natural auto flash fires when un-muted (fresh Act V climax, no pulse)
    await api("POST", "/api/set_act", { act: 5 });
    const ep6 = (await api("POST", "/api/next", { action: "STORY_CLIMAX" })).episode;
    const subT = ep6.editing && ep6.editing.subliminal ? ep6.editing.subliminal.t : null;
    let autoFlashSeen = false;
    if (subT !== null) {
      const limit = Math.ceil((subT + 1.6) * 1000);
      const t0 = Date.now();
      let prevFrames = (await cdp.eval("window.__directorOverlay.getFrameStats()")).flashFrames;
      while (Date.now() - t0 < limit) {
        await sleep(120);
        const s = await cdp.eval("window.__directorOverlay.getFrameStats()");
        if (s.flashFrames >= prevFrames + 2) { autoFlashSeen = true; break; }
      }
    }
    report.checks.autoSubliminalFlashFiresAtScheduledT = autoFlashSeen;
    report.autoFlash = { scheduledT: subT };

    // 6. Control console + Live FX Rack UI
    await cdp.send("Page.navigate", { url: BASE + "/control" });
    await sleep(2200);
    const ctrl = await cdp.eval(`({ title: document.title, rows: document.querySelectorAll('#fxNumGrid .fx-row').length, selects: document.querySelectorAll('#fxSelGrid select').length, sliders: document.querySelectorAll('#fxNumGrid input[type=range]').length, rack: !!document.getElementById('fxRack'), statusKv: document.getElementById('statusKv') ? document.getElementById('statusKv').children.length : 0 })`);
    report.control = ctrl;
    report.checks.controlRackRendered = !!(ctrl.rack && ctrl.rows === 16 && ctrl.selects === 4 && ctrl.sliders === 16);
    report.checks.controlStatusPopulated = ctrl.statusKv >= 8;
    await cdp.screenshot(join(OUT, "qa_control_fx_rack.png"));
    report.screenshots.push("qa_control_fx_rack.png");

    // 7. Console / exception audit across everything
    report.consoleErrors = cdp.errors();
    report.checks.zeroConsoleErrors = report.consoleErrors.length === 0;

    // Leave server clean
    await api("POST", "/api/fx", { reset: true });
    await api("POST", "/api/snap_chat", {});
  } catch (err) {
    report.fatal = String(err && err.stack ? err.stack : err);
  } finally {
    try { if (ws) ws.close(); } catch {}
    try { if (chrome) { if (process.platform === "win32") spawnSync("taskkill", ["/pid", String(chrome.pid), "/T", "/F"], { stdio: "ignore" }); else chrome.kill("SIGKILL"); } } catch {}
    await sleep(350);
    try { if (profile) rmSync(profile, { recursive: true, force: true }); } catch {}
  }

  const entries = Object.entries(report.checks);
  const failed = entries.filter(([, v]) => !v).map(([k]) => k);
  report.passed = entries.length - failed.length;
  report.total = entries.length;
  report.failed = failed;
  writeFileSync(join(OUT, "qa_live_report.json"), JSON.stringify(report, null, 2));
  console.log(JSON.stringify({ passed: report.passed, total: report.total, failed, fatal: report.fatal || null, consoleErrors: report.consoleErrors.slice(0, 6) }, null, 2));
  process.exit(report.fatal || failed.length ? 1 : 0);
}

main();
