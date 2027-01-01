import { accountInfo, clearAccountSessionState, csrfFetch } from "./auth-client.mjs";

const $ = (selector) => document.querySelector(selector);
const status = (message, error = false) => { $("#status").textContent = message; $("#status").className = error ? "error" : ""; };

async function send(url, data) {
  const response = await csrfFetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });
  const body = await response.json();
  if (!response.ok) throw new Error(`POST ${url} failed with HTTP ${response.status}${response.statusText ? ` ${response.statusText}` : ""}.${typeof body.error === "string" && body.error.trim() ? ` ${body.error.trim()}` : ""}`);
  return body;
}

async function showAdmin() {
  const response = await csrfFetch("/api/admin/users");
  if (!response.ok) throw new Error(`GET /api/admin/users failed with HTTP ${response.status}${response.statusText ? ` ${response.statusText}` : ""}.`);
  const data = await response.json();
  const host = $("#users"); host.replaceChildren();
  for (const user of data.users) {
    const row = document.createElement("tr");
    const add = (value) => { const cell = document.createElement("td"); cell.textContent = String(value); row.append(cell); return cell; };
    add(user.username); const roleCell = add(""); const role = document.createElement("select");
    for (const value of ["user", "admin"]) { const option = new Option(value, value); role.add(option); }
    role.value = user.role; roleCell.append(role);
    const activeCell = add(""); const active = document.createElement("input"); active.type = "checkbox"; active.checked = Boolean(user.active); activeCell.append(active);
    add(new Date(user.created_at * 1000).toLocaleDateString());
    const quotasCell = add(""); const quota = document.createElement("textarea"); quota.rows = 4; quota.cols = 28; quota.value = JSON.stringify(user.quotas, null, 2); quotasCell.append(quota);
    const actionCell = add(""); const button = document.createElement("button"); button.textContent = "Save"; actionCell.append(button);
    button.addEventListener("click", async () => {
      try {
        const parsed = JSON.parse(quota.value);
        const response = await csrfFetch(`/api/admin/users/${encodeURIComponent(user.id)}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ role: role.value, active: active.checked, quotas: parsed }) });
        const body = await response.json(); if (!response.ok) throw new Error(`PATCH /api/admin/users/${encodeURIComponent(user.id)} failed with HTTP ${response.status}${response.statusText ? ` ${response.statusText}` : ""}.${typeof body.error === "string" && body.error.trim() ? ` ${body.error.trim()}` : ""}`);
        status(`Updated ${user.username}.`); await showAdmin();
      } catch (error) { status(error.message, true); }
    }); host.append(row);
  }
  $("#usage").textContent = `Server usage: ${JSON.stringify(data.usage)}`;
}

async function render() {
  const info = await accountInfo();
  $("#signed-in").hidden = !info.account; $("#signed-out").hidden = Boolean(info.account);
  $("#admin").hidden = info.account?.role !== "admin";
  if (info.account) { $("#identity").textContent = `${info.account.username} (${info.account.role})`; $("#quota").textContent = `Your quotas: ${JSON.stringify(info.quotas)}`; }
  if (info.account?.role === "admin") await showAdmin();
}

for (const kind of ["login", "register"]) $("#" + kind).addEventListener("submit", async (event) => {
  event.preventDefault(); const button = event.target.querySelector("button"); button.disabled = true;
  try { await send(`/api/auth/${kind}`, Object.fromEntries(new FormData(event.target))); clearAccountSessionState(); localStorage.setItem("mlbench.auth.changed", String(Date.now())); location.reload(); }
  catch (error) { status(error.message, true); button.disabled = false; }
});
$("#password").addEventListener("submit", async (event) => {
  event.preventDefault(); try { const result = await send("/api/auth/password", Object.fromEntries(new FormData(event.target))); status(result.message); clearAccountSessionState(); localStorage.setItem("mlbench.auth.changed", String(Date.now())); location.reload(); }
  catch (error) { status(error.message, true); }
});
$("#logout").addEventListener("click", async () => { try { await send("/api/auth/logout", {}); clearAccountSessionState(); localStorage.setItem("mlbench.auth.changed", String(Date.now())); location.reload(); } catch (error) { status(error.message, true); } });
render().catch((error) => status(error.message, true));
