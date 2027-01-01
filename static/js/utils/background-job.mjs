const TERMINAL_STATES = new Set(["completed", "failed", "cancelled", "expired"]);

export async function waitForBackgroundResult(jobId, getJob, { onStatus = () => {}, wait = delay } = {}) {
  if (typeof jobId !== "string" || !jobId || typeof getJob !== "function") {
    throw new Error("A background job ID and job reader are required.");
  }
  let interval = 1000;
  while (true) {
    const job = await getJob(jobId);
    if (!job || !["queued", "running", "cancelling", ...TERMINAL_STATES].includes(job.status)) {
      throw new Error("The server returned an invalid job status. Check Job Manager.");
    }
    onStatus(job);
    if (TERMINAL_STATES.has(job.status)) {
      if (job.status !== "completed") {
        const detail = typeof job.error === "string" ? job.error.trim() : "";
        const error = new Error(detail && !/^(null|undefined|\[object Object\])$/i.test(detail)
          ? detail : `Background job ${job.status}. Check Job Manager or run the benchmark again.`);
        if (job.error_details && typeof job.error_details === "object") error.payload = job.error_details;
        throw error;
      }
      if (!job.result || typeof job.result !== "object") throw new Error("The background job completed without a result payload.");
      return job;
    }
    await wait(interval);
    interval = Math.min(5000, Math.ceil(interval * 1.5));
  }
}

function delay(milliseconds) {
  return new Promise((resolve) => setTimeout(resolve, milliseconds));
}
