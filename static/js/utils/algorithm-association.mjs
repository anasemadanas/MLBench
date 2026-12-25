export function algorithmIdentifier(item, fallbackIndex = 0) {
  return String(item?.algorithm ?? item?.algorithm_id ?? `model-${fallbackIndex}`);
}

export function findModelByAlgorithmId(models, algorithmId) {
  const wantedId = String(algorithmId ?? "");
  return (models || []).find((model) => model.algorithmId === wantedId) || null;
}
