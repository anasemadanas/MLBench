export const escapeHtml = value => String(value ?? "").replace(/[&<>"']/g, char => ({ "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;" }[char]));
export const metric = value => value === null || value === undefined || value === "" ? "—" : (Number.isFinite(Number(value)) ? Number(value).toFixed(4) : "—");
