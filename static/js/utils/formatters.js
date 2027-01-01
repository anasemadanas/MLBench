export const escapeHtml = value => String(value ?? "").replace(/[&<>"']/g, char => ({ "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;" }[char]));
export const metric = value => value === null || value === undefined || value === "" ? "—" : (Number.isFinite(Number(value)) ? Number(value).toFixed(4) : "—");
export const metricLabel = name => name === "mape" ? "MAPE (%)" : String(name ?? "");
export const formatMetricValue = (name, value, digits = 5) => {
  if (value === null || value === undefined || value === "" || !Number.isFinite(Number(value))) return "—";
  const formatted = Number(value).toFixed(digits);
  return name === "mape" ? `${formatted}%` : formatted;
};
