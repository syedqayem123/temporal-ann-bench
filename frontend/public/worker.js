import factory from "./vendor/hnswlib.mjs";
import { SearchLab, decodeDataset, compareSearches, sweepWindows } from "./search.js";

let loaded;
let library;

async function getLab(manifest, workloadID) {
  if (loaded?.id === workloadID) return loaded.lab;
  const workload = manifest.workloads.find(({ id }) => id === workloadID);
  const response = await fetch(new URL(`./data/${workload.file}`, import.meta.url));
  if (!response.ok) throw new Error("Could not download the demo dataset.");
  const dataset = decodeDataset(await response.arrayBuffer(), manifest, workload);
  library ??= await factory();
  const started = performance.now();
  const lab = new SearchLab(library, dataset, manifest.seed);
  loaded?.lab.close();
  loaded = { id: workloadID, lab, setup: performance.now() - started };
  return lab;
}

self.onmessage = async ({ data: { request, action, manifest, workload, config } }) => {
  try {
    const lab = await getLab(manifest, workload);
    if (action === "sweep") {
      const results = sweepWindows(lab, manifest.duration, config);
      self.postMessage({ request, results });
      return;
    }
    const vector = config.vector ?? lab.queryVector(config.queryIndex);
    const results = compareSearches(lab, { ...config, vector });
    self.postMessage({
      request, results, histogram: lab.histogram(manifest.duration, 60), setup: loaded.setup,
    });
  } catch (error) {
    self.postMessage({ request, error: error?.message ?? String(error) });
  }
};
