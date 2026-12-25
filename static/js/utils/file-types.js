const DATASET_EXTENSIONS = new Set([".csv", ".json", ".txt", ".xlsx"]);

export function datasetFileExtension(filename) {
  const name = String(filename ?? "");
  const dot = name.lastIndexOf(".");
  return dot < 0 ? "" : name.slice(dot).toLowerCase();
}

export function isSupportedDatasetFile(filename) {
  return DATASET_EXTENSIONS.has(datasetFileExtension(filename));
}
