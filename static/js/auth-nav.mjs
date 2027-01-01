import { accountInfo, clearAccountSessionState, csrfFetch } from "./auth-client.mjs";

const nav = document.querySelector("#paradigmNav");
if (nav) accountInfo().then((info) => {
  const host = nav.querySelector("div") || nav;
  const label = document.createElement("span");
  label.className = "text-xs text-slate-400 px-2";
  label.textContent = info.account ? `${info.account.username} · ${info.account.role}` : "Guest";
  host.append(label);
  if (info.account) {
    const button = document.createElement("button");
    button.type = "button"; button.textContent = "Sign out";
    button.className = "text-xs text-sky-300 px-2";
    button.addEventListener("click", async () => {
      button.disabled = true;
      try {
        const response = await csrfFetch("/api/auth/logout", { method: "POST" });
        if (!response.ok) throw new Error("Sign out failed. Retry from the Account page.");
        clearAccountSessionState(); localStorage.setItem("mlbench.auth.changed", String(Date.now())); location.href = "/account.html";
      } catch (error) { button.disabled = false; label.textContent = error.message; }
    });
    host.append(button);
  }
}).catch(() => {});
