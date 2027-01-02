import { addMetricDefinitions } from "./formatters.js";

export async function downloadResponse(response, filename) {
  let blob;
  if (response.headers.get("content-type")?.includes("application/json")) {
    const payload = await response.clone().json();
    if (Array.isArray(payload?.models)) {
      blob = new Blob([JSON.stringify(addMetricDefinitions(payload), null, 2)], { type: "application/json;charset=utf-8" });
    }
  }
  if (!blob) blob = await response.blob();
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
}
