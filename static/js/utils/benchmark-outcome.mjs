export function benchmarkOutcome(models) {
  const all = Array.isArray(models) ? models : [];
  const successful = all.filter((model) => model?.status === "success").length;
  const failed = all.length - successful;
  const failedRepeats = all.reduce((total, model) => total + (Number(model?.failed_repeats) || 0), 0);
  if (successful === 0) {
    return {
      tone: "error",
      message: "Benchmark finished, but all selected algorithms failed. Review the per-algorithm error details."
    };
  }
  if (failed > 0 || failedRepeats > 0) {
    const repeatNote = failedRepeats > 0 ? ` ${failedRepeats} repeat(s) also failed.` : "";
    return {
      tone: "warn",
      message: `Benchmark completed: ${successful} model(s) succeeded and ${failed} failed.${repeatNote} See each model's status for details.`
    };
  }
  return { tone: "success", message: "Benchmark completed successfully." };
}
