export function isValidConfusionMatrix(matrix) {
  return Array.isArray(matrix) && matrix.length > 0 && matrix.every((row) => Array.isArray(row) && row.length === matrix.length && row.every((value) => typeof value === "number" && Number.isFinite(value)));
}

export function confusionMatrixFor(item) {
  const details = item?.details && typeof item.details === "object" ? item.details : {};
  return [details.confusion_matrix, details.matrix, item?.confusion_matrix].find(isValidConfusionMatrix) || [];
}
