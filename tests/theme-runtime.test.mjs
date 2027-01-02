import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { createServer } from "node:net";
import test from "node:test";

const browserPath = process.env.MLBENCH_BROWSER || [
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
].find(existsSync);
const pythonPath = process.env.MLBENCH_PYTHON || resolve(".venv/Scripts/python.exe");
const screenshotDirectory = resolve("test-results/theme-regression");

function freePort() {
  return new Promise((resolvePort, reject) => {
    const server = createServer();
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const port = server.address().port;
      server.close((error) => error ? reject(error) : resolvePort(port));
    });
  });
}

async function waitFor(check, message, timeoutMs = 12000) {
  const expires = Date.now() + timeoutMs;
  while (Date.now() < expires) {
    try { const value = await check(); if (value) return value; } catch { /* Browser or server is still navigating. */ }
    await new Promise((resolveWait) => setTimeout(resolveWait, 100));
  }
  throw new Error(message);
}

function connect(socket, onEvent = () => {}) {
  let nextId = 0;
  const pending = new Map();
  socket.addEventListener("message", (event) => {
    const message = JSON.parse(event.data);
    onEvent(message);
    if (message.id && pending.has(message.id)) {
      const handlers = pending.get(message.id);
      pending.delete(message.id);
      if (message.error) handlers.reject(new Error(message.error.message)); else handlers.resolve(message);
    }
  });
  const call = (method, params = {}) => new Promise((resolveCall, rejectCall) => {
    const id = ++nextId;
    pending.set(id, { resolve: resolveCall, reject: rejectCall });
    socket.send(JSON.stringify({ id, method, params }));
  });
  const evaluate = async (expression) => {
    const response = await call("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
    if (response.result.exceptionDetails) throw new Error(response.result.exceptionDetails.exception?.description || "Browser evaluation failed");
    return response.result.result.value;
  };
  return { call, evaluate };
}

function contrastRatio(first, second) {
  const channels = (value) => {
    const match = value.match(/rgba?\((\d+),\s*(\d+),\s*(\d+)(?:,\s*([\d.]+))?\)/);
    assert.ok(match, `Expected a computed RGB color, received ${value}`);
    const alpha = Number(match[4] ?? 1);
    return match.slice(1, 4).map((channel) => (Number(channel) * alpha + 255 * (1 - alpha)) / 255);
  };
  const luminance = (value) => channels(value).map((channel) => channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4)
    .reduce((sum, channel, index) => sum + channel * [0.2126, 0.7152, 0.0722][index], 0);
  const values = [luminance(first), luminance(second)].sort((a, b) => b - a);
  return (values[0] + 0.05) / (values[1] + 0.05);
}

test("Edge preserves selected theme across pages, history, System changes and tabs", {
  skip: !browserPath || !existsSync(pythonPath) || typeof WebSocket === "undefined",
  timeout: 150000,
}, async () => {
  const appPort = await freePort();
  const debugPort = await freePort();
  const profile = mkdtempSync(join(tmpdir(), "mlbench-theme-browser-"));
  const server = spawn(pythonPath, ["-c", `from werkzeug.serving import make_server; from app import app; make_server("127.0.0.1", ${appPort}, app).serve_forever()`], {
    cwd: process.cwd(), stdio: "ignore",
  });
  let browser;
  let sockets = [];
  try {
    const base = `http://127.0.0.1:${appPort}`;
    await waitFor(async () => (await fetch(`${base}/knowledge-center.html`)).ok, "Flask test server did not start");
    browser = spawn(browserPath, [
      "--headless=new", "--disable-gpu", "--disable-background-networking", "--no-first-run", "--no-default-browser-check",
      `--remote-debugging-port=${debugPort}`, `--user-data-dir=${profile}`, "--window-size=1440,1000", `${base}/knowledge-center.html`,
    ], { stdio: "ignore" });
    const firstTarget = await waitFor(async () => {
      const items = await (await fetch(`http://127.0.0.1:${debugPort}/json`)).json();
      return items.find((item) => item.type === "page" && item.url.includes("knowledge-center.html"));
    }, "Edge did not open Knowledge Center");
    const firstSocket = new WebSocket(firstTarget.webSocketDebuggerUrl);
    sockets.push(firstSocket);
    await new Promise((resolveOpen, rejectOpen) => {
      firstSocket.addEventListener("open", resolveOpen, { once: true });
      firstSocket.addEventListener("error", rejectOpen, { once: true });
    });
    const requestedUrls = [];
    const browserErrors = new Map();
    let activePath = "/knowledge-center.html";
    const page = connect(firstSocket, (message) => {
      if (message.method === "Network.requestWillBeSent") requestedUrls.push(message.params.request.url);
      if (message.method === "Runtime.exceptionThrown") {
        const description = message.params.exceptionDetails.exception?.description || message.params.exceptionDetails.text || "Unknown browser exception";
        const signature = `${activePath} ${description.split("\n").slice(0, 4).join(" ")}`;
        browserErrors.set(signature, (browserErrors.get(signature) || 0) + 1);
      }
    });
    await page.call("Runtime.enable"); await page.call("Page.enable"); await page.call("Network.enable");
    const waitForControl = (expectedLocation = "/knowledge-center.html") => {
      const expected = new URL(expectedLocation, base);
      return waitFor(async () => page.evaluate(`JSON.stringify({preference:document.documentElement.dataset.themePreference,theme:document.documentElement.dataset.theme,selector:document.querySelector('[data-theme-choice]')?.value,path:location.pathname,search:location.search})`).then((value) => {
      const state = JSON.parse(value || "{}");
        return state.selector && state.path === expected.pathname
          && (!expected.search || state.search === expected.search) ? state : null;
      }), `Shared theme control did not initialize at ${expectedLocation}`);
    };
    const choose = async (value) => {
      await waitFor(async () => page.evaluate("Boolean(document.querySelector('[data-theme-choice]'))"), "Theme selector disappeared during navigation");
      return page.evaluate(`(()=>{const control=document.querySelector('[data-theme-choice]');control.value=${JSON.stringify(value)};control.dispatchEvent(new Event('change',{bubbles:true}));return true})()`);
    };
    const navigate = async (path) => {
      activePath = path;
      await page.evaluate(`location.assign(${JSON.stringify(path)})`);
      const target = new URL(path, base);
      const state = await waitForControl(`${target.pathname}${target.search}`);
      if (new URL(path, base).pathname === "/index.html" && !page.algorithmRequirementsChecked) {
        const serialized = await waitFor(async () => {
          const value = await page.evaluate(`(()=>{const labels=[...document.querySelectorAll('#algorithmArea [data-parameter-control][data-requires]')];if(!labels.length)return null;const samples=labels.map(label=>{const value=JSON.parse(label.dataset.requires);return {raw:label.dataset.requires,algorithm:label.closest('[data-cost-algorithm]')?.dataset.costAlgorithm||null,parameter:label.querySelector('[data-parameter]')?.dataset.parameter||null,all:Object.hasOwn(value,'all'),any:Object.hasOwn(value,'any')}});return JSON.stringify({count:samples.length,allOnly:samples.filter(x=>x.all&&!x.any).length,anyOnly:samples.filter(x=>x.any&&!x.all).length,samples:samples.filter(x=>x.all!==x.any).slice(0,6)})})()`);
          return value && value !== "null" ? value : null;
        });
        const details = JSON.parse(serialized);
        assert.ok(details.allOnly > 0 && details.anyOnly > 0, `Edge must reproduce both generated conditional requirement shapes: ${JSON.stringify(details)}`);
        page.algorithmRequirementsChecked = true;
        console.log(`Rendered conditional requirement shapes — all-only ${details.allOnly}, any-only ${details.anyOnly}; samples ${JSON.stringify(details.samples)}`);
      }
      return state;
    };
    const verifyState = async (preference, theme, path) => {
      const state = await waitForControl(path);
      assert.deepEqual({ preference: state.preference, theme: state.theme, selector: state.selector, path: state.path }, { preference, theme, selector: preference, path });
      return state;
    };
    await waitForControl();

    await choose("light");
    await verifyState("light", "light", "/knowledge-center.html");
    await navigate("/dashboard.html"); await verifyState("light", "light", "/dashboard.html");
    assert.match(await waitFor(async () => page.evaluate("document.querySelector('#sourceList')?.textContent")), /Run a benchmark or save an experiment/, "empty Dashboard state must render under Light Mode");
    const requestsBeforeThemeSwitch = requestedUrls.length;
    await choose("dark"); await verifyState("dark", "dark", "/dashboard.html");
    assert.equal(requestedUrls.length, requestsBeforeThemeSwitch, "theme switching must not issue another HTTP request");
    await choose("light"); await verifyState("light", "light", "/dashboard.html");
    await navigate("/library-directory.html"); await verifyState("light", "light", "/library-directory.html");
    await navigate("/index.html"); await verifyState("light", "light", "/index.html");
    await page.call("Page.reload"); await verifyState("light", "light", "/index.html");
    await page.evaluate("history.back()"); await verifyState("light", "light", "/library-directory.html");
    await page.evaluate("history.forward()"); await verifyState("light", "light", "/index.html");

    await choose("dark"); await verifyState("dark", "dark", "/index.html");
    await navigate("/knowledge-center.html"); await verifyState("dark", "dark", "/knowledge-center.html");
    await page.evaluate(`sessionStorage.setItem('mlbench.dashboard.current-results.v1',JSON.stringify({supervised:{id:'theme-check',name:'Theme regression sample',source:'current',learning_paradigm:'supervised',result:{models:[{algorithm_id:'LogisticRegression',algorithm_name:'Logistic Regression',status:'completed',metrics:{accuracy:0.94},fold_results:[{metrics:{accuracy:0.93}},{metrics:{accuracy:0.95}}],training_time:0.01,prediction_time:0.001}]}}}))`);
    await navigate("/dashboard.html"); await verifyState("dark", "dark", "/dashboard.html");
    await waitFor(async () => page.evaluate("Boolean(document.querySelector('#sourceList [data-source-id]') && document.querySelector('#kpis .kpi'))"), "Populated Dashboard sample did not render");
    await navigate("/library-directory.html"); await verifyState("dark", "dark", "/library-directory.html");
    await navigate("/index.html"); await verifyState("dark", "dark", "/index.html");

    await page.call("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "light" }] });
    await choose("system"); await verifyState("system", "light", "/index.html");
    await page.call("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
    await waitFor(async () => { const s = await waitForControl("/index.html"); return s.theme === "dark" ? s : null; }, "System theme did not follow dark OS preference");
    await verifyState("system", "dark", "/index.html");
    await page.call("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "light" }] });
    await waitFor(async () => { const s = await waitForControl("/index.html"); return s.theme === "light" ? s : null; }, "System theme did not follow light OS preference");

    const browserVersion = await (await fetch(`http://127.0.0.1:${debugPort}/json/version`)).json();
    const browserSocket = new WebSocket(browserVersion.webSocketDebuggerUrl);
    sockets.push(browserSocket);
    await new Promise((resolveOpen, rejectOpen) => {
      browserSocket.addEventListener("open", resolveOpen, { once: true });
      browserSocket.addEventListener("error", rejectOpen, { once: true });
    });
    const browserControl = connect(browserSocket);
    const created = await browserControl.call("Target.createTarget", { url: `${base}/library-directory.html` });
    const secondTarget = await waitFor(async () => {
      const items = await (await fetch(`http://127.0.0.1:${debugPort}/json`)).json();
      return items.find((item) => item.id === created.result.targetId);
    }, "New tab did not open Library Directory");
    const secondSocket = new WebSocket(secondTarget.webSocketDebuggerUrl);
    sockets.push(secondSocket);
    await new Promise((resolveOpen, rejectOpen) => {
      secondSocket.addEventListener("open", resolveOpen, { once: true });
      secondSocket.addEventListener("error", rejectOpen, { once: true });
    });
    const second = connect(secondSocket);
    await second.call("Runtime.enable"); await second.call("Page.enable");
    await waitFor(async () => second.evaluate(`Boolean(document.querySelector('[data-theme-choice]'))`));
    await second.evaluate(`(()=>{const control=document.querySelector('[data-theme-choice]');control.value='dark';control.dispatchEvent(new Event('change',{bubbles:true}))})()`);
    await waitFor(async () => { const state = await waitForControl("/index.html"); return state.preference === "dark" && state.selector === "dark" ? state : null; }, "Theme preference did not synchronize from the second browser tab");
    await verifyState("dark", "dark", "/index.html");
    assert.equal(JSON.parse(await second.evaluate(`JSON.stringify({preference:document.documentElement.dataset.themePreference,theme:document.documentElement.dataset.theme,selector:document.querySelector('[data-theme-choice]').value})`)).selector, "dark");
    for (const path of ["/benchmark-report.html", "/tree-visualization.html", "/statistical-analysis.html", "/model-manager.html", "/advisor.html", "/account.html", "/jobs.html", "/api-docs.html", "/hyperparameter-optimization.html", "/mathematical-foundations.html", "/interactive-demonstrations.html", "/dataset-tutorials.html", "/advanced-methods.html"]) {
      await navigate(path);
      await verifyState("dark", "dark", path);
    }
    for (const path of ["/index.html?task=classification", "/index.html?task=regression", "/index.html?paradigm=unsupervised&task_type=clustering", "/index.html?paradigm=semi_supervised", "/index.html?paradigm=self_supervised", "/index.html?paradigm=reinforcement"]) {
      await navigate(path);
      await verifyState("dark", "dark", "/index.html");
    }

    await navigate("/knowledge-center.html");
    await choose("light");
    const knowledgeColors = JSON.parse(await page.evaluate(`JSON.stringify((()=>{const pick=(selector)=>{const element=document.querySelector(selector);if(!element)return null;const style=getComputedStyle(element);return {color:style.color,background:style.backgroundColor,border:style.borderColor}};const control=document.querySelector('#knowledgeSearch');control.focus({focusVisible:true});const focus=getComputedStyle(control);return {nav:pick('#mlbenchTopNav .mlbench-nav-group>summary'),navSurface:pick('#mlbenchTopNav'),filter:pick('.knowledge-search-panel label'),beginner:pick('[data-mode="beginner"]'),panel:pick('.knowledge-search-panel'),field:pick('#knowledgeSearch'),focus:{color:focus.outlineColor,width:focus.outlineWidth},statuses:[...document.querySelectorAll('.support-green,.support-amber,.support-red,.support-gray')].slice(0,4).map(e=>({color:getComputedStyle(e).color,background:getComputedStyle(e).backgroundColor}))}})())`));
    assert.ok(knowledgeColors.nav && knowledgeColors.filter && knowledgeColors.beginner && knowledgeColors.panel, "Knowledge Center theme targets must render in Edge");
    assert.equal(knowledgeColors.nav.color, "rgb(30, 41, 59)");
    assert.equal(knowledgeColors.filter.color, "rgb(51, 65, 85)");
    assert.ok(contrastRatio(knowledgeColors.nav.color, knowledgeColors.navSurface.background) >= 4.5, "Knowledge Center navigation text must meet WCAG AA normal-text contrast");
    assert.ok(contrastRatio(knowledgeColors.filter.color, knowledgeColors.panel.background) >= 4.5, "Knowledge Center filter labels must meet WCAG AA normal-text contrast");
    assert.ok(contrastRatio(knowledgeColors.beginner.color, knowledgeColors.beginner.background) >= 4.5, `Knowledge Center mode control contrast must meet WCAG AA: ${JSON.stringify(knowledgeColors.beginner)}`);
    assert.ok(contrastRatio(knowledgeColors.field.border, knowledgeColors.panel.background) >= 3, `Knowledge Center input boundary must meet WCAG AA: ${JSON.stringify(knowledgeColors.field)}`);
    assert.ok(parseFloat(knowledgeColors.focus.width) >= 2 && contrastRatio(knowledgeColors.focus.color, knowledgeColors.panel.background) >= 3, "Keyboard focus indicator must be visible and meet WCAG AA non-text contrast");
    const knowledgeContrast = {
      navigation: contrastRatio(knowledgeColors.nav.color, knowledgeColors.navSurface.background),
      filters: contrastRatio(knowledgeColors.filter.color, knowledgeColors.panel.background),
      mode: contrastRatio(knowledgeColors.beginner.color, knowledgeColors.beginner.background),
      fieldBorder: contrastRatio(knowledgeColors.field.border, knowledgeColors.panel.background),
      focus: contrastRatio(knowledgeColors.focus.color, knowledgeColors.panel.background),
    };
    console.log(`Light Mode WCAG AA ratios — Knowledge Center navigation ${knowledgeContrast.navigation.toFixed(2)}:1, filter labels ${knowledgeContrast.filters.toFixed(2)}:1, mode button ${knowledgeContrast.mode.toFixed(2)}:1, field boundary ${knowledgeContrast.fieldBorder.toFixed(2)}:1, focus ${knowledgeContrast.focus.toFixed(2)}:1`);
    await page.evaluate("document.activeElement.blur()");
    await page.call("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
    assert.equal(await page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), true, "Knowledge Center must fit a mobile viewport in Light Mode");
    mkdirSync(screenshotDirectory, { recursive: true });
    await page.evaluate("window.scrollTo(0,0)");
    await page.evaluate(`(()=>{const style=document.createElement('style');style.id='theme-before-capture';style.textContent='body>.topbar{background:#020617ef!important;color:#cbd5e1!important}.knowledge-search-panel label{color:#cbd5e1!important}.mode-control button{color:#0f172a!important;background:#020617!important}';document.head.append(style)})()`);
    const knowledgeBefore = await page.call("Page.captureScreenshot", { format: "png", captureBeyondViewport: false });
    writeFileSync(join(screenshotDirectory, "knowledge-center-light-before.png"), Buffer.from(knowledgeBefore.result.data, "base64"));
    await page.evaluate("document.querySelector('#theme-before-capture').remove()");
    const knowledgeAfter = await page.call("Page.captureScreenshot", { format: "png", captureBeyondViewport: false });
    writeFileSync(join(screenshotDirectory, "knowledge-center-light-after.png"), Buffer.from(knowledgeAfter.result.data, "base64"));

    await page.call("Emulation.setDeviceMetricsOverride", { width: 1440, height: 1000, deviceScaleFactor: 1, mobile: false });
    await navigate("/dashboard.html"); await verifyState("light", "light", "/dashboard.html");
    const dashboardColors = JSON.parse(await page.evaluate(`JSON.stringify((()=>{const pick=(selector)=>{const element=document.querySelector(selector);if(!element)return null;const style=getComputedStyle(element);return {color:style.color,background:style.backgroundColor}};return {source:pick('.source-panel'),heading:pick('.source-panel h2'),button:pick('#loadExperiments'),print:pick('#dashboardPrint'),export:pick('#dashboardExportJson'),toolbar:pick('.toolbar'),status:pick('#dashboardStatus')}})())`));
    assert.ok(dashboardColors.source && dashboardColors.heading && dashboardColors.button && dashboardColors.toolbar, "Dashboard theme targets must render in Edge");
    assert.equal(dashboardColors.source.background, "rgb(255, 255, 255)");
    assert.equal(dashboardColors.button.color, "rgb(255, 255, 255)");
    assert.ok(contrastRatio(dashboardColors.heading.color, dashboardColors.source.background) >= 4.5, "Dashboard panel headings must meet WCAG AA normal-text contrast");
    assert.ok(contrastRatio(dashboardColors.button.color, dashboardColors.button.background) >= 4.5, "Dashboard primary controls must meet WCAG AA normal-text contrast");
    assert.ok(contrastRatio(dashboardColors.print.color, dashboardColors.print.background) >= 4.5, "Dashboard print controls must meet WCAG AA normal-text contrast");
    assert.ok(contrastRatio(dashboardColors.export.color, dashboardColors.export.background) >= 4.5, "Dashboard export controls must meet WCAG AA normal-text contrast");
    console.log(`Light Mode WCAG AA ratios — Dashboard heading ${contrastRatio(dashboardColors.heading.color, dashboardColors.source.background).toFixed(2)}:1, primary button ${contrastRatio(dashboardColors.button.color, dashboardColors.button.background).toFixed(2)}:1`);
    await page.call("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
    assert.equal(await page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), true, "Dashboard must fit a mobile viewport in Light Mode");
    await page.call("Emulation.setDeviceMetricsOverride", { width: 1440, height: 1000, deviceScaleFactor: 1, mobile: false });
    await page.evaluate("window.scrollTo(0,0)");
    await page.evaluate(`(()=>{const style=document.createElement('style');style.id='theme-before-capture';style.textContent='.source-panel,.toolbar{background:#0f172adb!important;color:#0f172a!important}.source-panel h2{color:#0f172a!important}#loadExperiments,#dashboardPrint,#dashboardExportJson{background:#020617!important;color:#0f172a!important}';document.head.append(style)})()`);
    const dashboardBefore = await page.call("Page.captureScreenshot", { format: "png", captureBeyondViewport: false });
    writeFileSync(join(screenshotDirectory, "analytics-dashboard-light-before.png"), Buffer.from(dashboardBefore.result.data, "base64"));
    await page.evaluate("document.querySelector('#theme-before-capture').remove()");
    await page.evaluate("window.scrollTo(0,0)");
    const dashboardAfter = await page.call("Page.captureScreenshot", { format: "png", captureBeyondViewport: false });
    writeFileSync(join(screenshotDirectory, "analytics-dashboard-light-after.png"), Buffer.from(dashboardAfter.result.data, "base64"));
    const selectionErrors = [...browserErrors.entries()].filter(([error]) => /algorithm-selection\.mjs/.test(error));
    const selectionExceptionCount = selectionErrors.reduce((total, [, count]) => total + count, 0);
    assert.equal(selectionExceptionCount, 0, `algorithm-selection runtime exceptions must remain at zero: ${JSON.stringify(selectionErrors)}`);
    console.log(`Algorithm selection exceptions during Edge route walk: ${selectionExceptionCount}`);
    const themeErrors = [...browserErrors.keys()].filter((error) => /theme\.mjs|top-navigation|mlbench-theme/i.test(error));
    assert.deepEqual(themeErrors, [], `theme changes must not produce uncaught JavaScript errors: ${themeErrors.join("; ")}`);
    if (browserErrors.size) console.log(`Unrelated browser exception signatures observed during the full route walk: ${JSON.stringify([...browserErrors])}`);
  } finally {
    sockets.forEach((socket) => socket.close());
    if (browser && browser.exitCode === null) {
      const exited = new Promise((resolveExit) => browser.once("exit", resolveExit));
      browser.kill();
      await Promise.race([exited, new Promise((resolveExit) => setTimeout(resolveExit, 3000))]);
    }
    server.kill();
    try { rmSync(profile, { recursive: true, force: true }); } catch { /* Windows may retain short-lived browser profile locks. */ }
  }
});
