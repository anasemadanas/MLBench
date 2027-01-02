import { accountInfo, clearAccountSessionState, csrfFetch } from "./auth-client.mjs";
import { initializeThemeControl } from "./theme.mjs";
import { bindExclusiveDropdowns } from "./utils/exclusive-dropdowns.mjs";

const groups = [
  ["Supervised", [
    ["Classification", "/index.html?task=classification"], ["Regression", "/index.html?task=regression"],
  ]],
  ["Unsupervised", [
    ["Clustering", "/index.html?paradigm=unsupervised&task_type=clustering"],
    ["Dimensionality Reduction", "/index.html?paradigm=unsupervised&task_type=dimensionality_reduction"],
    ["Anomaly Detection", "/index.html?paradigm=unsupervised&task_type=anomaly_detection"],
  ]],
  ["Advanced", [
    ["Semi-Supervised Learning", "/index.html?paradigm=semi_supervised"],
    ["Self-Supervised Learning", "/index.html?paradigm=self_supervised"],
    ["Reinforcement Learning", "/index.html?paradigm=reinforcement"],
  ]],
  ["Tools", [
    ["Dataset Manager", "/index.html#datasetSection"], ["Data Explorer & Feature Ranking", "/index.html?tool=ranking"], ["Smart Dataset Advisor", "/advisor.html"],
    ["Experiment History", "/index.html?paradigm=experiment-history"], ["Results Dashboard", "/dashboard.html"],
    ["Statistical Analysis", "/statistical-analysis.html"], ["Model Manager", "/model-manager.html"],
    ["Job Manager", "/jobs.html"],
  ]],
  ["Resources", [
    ["Knowledge Center", "/knowledge-center.html"],
    ["Library Directory", "/library-directory.html"],
    ["Hyperparameter Search", "/hyperparameter-optimization.html"],
    ["Mathematical Foundations", "/mathematical-foundations.html"],
    ["Interactive Demonstrations", "/interactive-demonstrations.html"],
    ["Dataset Tutorials", "/dataset-tutorials.html"],
    ["Advanced Methods", "/advanced-methods.html"],
    ["REST API Documentation", "/api-docs.html"],
  ]],
];

function link(label, href, active) {
  const anchor = document.createElement("a");
  anchor.href = href;
  anchor.textContent = label;
  if (active) anchor.setAttribute("aria-current", "page");
  return anchor;
}

function isActive(href) {
  const url = new URL(href, location.origin);
  if (url.pathname !== location.pathname) return false;
  const target = url.searchParams;
  const current = new URLSearchParams(location.search);
  const targetTool = target.get("tool");
  const currentTool = current.get("tool");
  if (targetTool || currentTool) return targetTool === currentTool && Boolean(targetTool);
  const targetParadigm = target.get("paradigm");
  const currentParadigm = current.get("paradigm");
  const targetTask = target.get("task") || (!targetParadigm ? "classification" : null);
  const currentTask = current.get("task") || (!currentParadigm ? "classification" : null);
  return targetParadigm === currentParadigm
    && targetTask === currentTask
    && target.get("task_type") === current.get("task_type");
}

const nav = document.createElement("nav");
nav.id = "mlbenchTopNav";
nav.setAttribute("aria-label", "Main navigation");
const inner = document.createElement("div");
inner.className = "mlbench-nav-inner";
const brand = link("MLBench", "/index.html", location.pathname === "/" || location.pathname === "/index.html");
brand.className = "mlbench-brand";
inner.append(brand);

for (const [name, items] of groups) {
  const details = document.createElement("details");
  details.className = "mlbench-nav-group";
  details.dataset.exclusiveDropdown = "";
  const summary = document.createElement("summary");
  summary.textContent = name;
  summary.dataset.exclusiveDropdownTrigger = "";
  details.append(summary);
  const menu = document.createElement("div");
  menu.className = "mlbench-nav-menu";
  for (const [label, href] of items) menu.append(link(label, href, isActive(href)));
  details.append(menu);
  inner.append(details);
}

const account = document.createElement("details");
account.className = "mlbench-nav-group mlbench-account";
account.dataset.exclusiveDropdown = "";
const accountSummary = document.createElement("summary");
accountSummary.textContent = "Account";
accountSummary.dataset.exclusiveDropdownTrigger = "";
const accountMenu = document.createElement("div");
accountMenu.className = "mlbench-nav-menu";
accountMenu.append(link("My Account", "/account.html", location.pathname === "/account.html"));
account.append(accountSummary, accountMenu);
inner.append(account);
initializeThemeControl(inner);
nav.append(inner);
document.body.insertBefore(nav, document.body.firstChild);
bindExclusiveDropdowns(nav, document, ".mlbench-nav-group");

// Replace only the old page-level primary navigation. Nested visualization tabs remain untouched.
for (const old of document.querySelectorAll("body > nav:not(#mlbenchTopNav)")) old.hidden = true;

accountInfo().then((info) => {
  if (info.account?.role === "admin") accountMenu.append(link("Administration", "/account.html#admin", location.hash === "#admin"));
  if (info.account) {
    const logout = document.createElement("button");
    logout.type = "button";
    logout.textContent = `Log out · ${info.account.username}`;
    logout.addEventListener("click", async () => {
      logout.disabled = true;
      try {
        const response = await csrfFetch("/api/auth/logout", { method: "POST" });
        if (!response.ok) throw new Error(`Sign out failed (${response.status}). Retry from My Account.`);
        clearAccountSessionState();
        localStorage.setItem("mlbench.auth.changed", String(Date.now()));
        location.assign("/account.html");
      } catch (error) {
        logout.disabled = false;
        logout.textContent = error.message;
      }
    });
    accountMenu.append(logout);
  }
}).catch(() => {});
