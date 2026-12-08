export const DAY = 86_400;
export const BUCKET = 7 * DAY;
export const METHODS = [
  { id: "exact", name: "Exact scan", detail: "Ground truth over eligible vectors" },
  { id: "post", name: "HNSW post-filter", detail: "Filter after retrieving candidates" },
  { id: "filtered", name: "HNSW filter callback", detail: "Admit eligible IDs during search" },
  { id: "buckets", name: "Time-bucketed HNSW", detail: "Graph search with exact boundary scans" },
];

export function lowerBound(sorted, timestamp) {
  let lower = 0;
  let upper = sorted.length;
  while (lower < upper) {
    const middle = Math.floor((lower + upper) / 2);
    if (sorted[middle] < timestamp) lower = middle + 1;
    else upper = middle;
  }
  return lower;
}

export function centeredWindow(anchor, fraction, duration) {
  const width = Math.max(1, Math.round(fraction * duration));
  const start = Math.max(0, Math.min(duration - width, anchor - Math.floor(width / 2)));
  return { start, end: start + width };
}

export function decodeDataset(buffer, manifest, workload) {
  const { rows, dimensions } = manifest;
  const timestampBytes = rows * Uint32Array.BYTES_PER_ELEMENT;
  const vectorCount = rows * dimensions;
  const queryOffset = timestampBytes + vectorCount * Float32Array.BYTES_PER_ELEMENT;
  if (buffer.byteLength !== queryOffset + workload.anchors.length * dimensions * Float32Array.BYTES_PER_ELEMENT) {
    throw new Error("The downloaded dataset has an unexpected size.");
  }
  return {
    dimensions,
    timestamps: new Uint32Array(buffer, 0, rows),
    vectors: new Float32Array(buffer, timestampBytes, vectorCount),
    queryVectors: new Float32Array(buffer, queryOffset),
    anchors: workload.anchors,
  };
}

function compare(left, right) {
  return left.distance - right.distance || left.id - right.id;
}

function along(start, end) {
  return {
    *[Symbol.iterator]() {
      for (let id = start; id < end; id += 1) yield id;
    },
  };
}

export class SearchLab {
  constructor(library, dataset, seed) {
    Object.assign(this, dataset);
    this.library = library;
    this.seed = seed;
    this.scratch = new library.VectorFloat();
    for (let dimension = 0; dimension < this.dimensions; dimension += 1) this.scratch.push_back(0);

    this.buckets = [];
    try {
      this.graph = this.buildGraph(0, this.timestamps.length);
      for (let lower = 0; lower < this.timestamps.length;) {
        const start = Math.floor(this.timestamps[lower] / BUCKET) * BUCKET;
        const end = start + BUCKET;
        const upper = lowerBound(this.timestamps, end);
        this.buckets.push({ start, end, lower, upper, graph: this.buildGraph(lower, upper) });
        lower = upper;
      }
    } catch (error) {
      this.close();
      throw error;
    }
  }

  close() {
    this.graph?.delete();
    for (const bucket of this.buckets) bucket.graph.delete();
    this.scratch.delete();
  }

  copyVector(buffer, offset = 0) {
    for (let i = 0; i < this.dimensions; i += 1) this.scratch.set(i, buffer[offset + i]);
  }

  buildGraph(lower, upper) {
    const graph = new this.library.HierarchicalNSW("l2", this.dimensions, "");
    try {
      graph.initIndex(upper - lower, 16, 100, this.seed);
      for (let id = lower; id < upper; id += 1) {
        this.copyVector(this.vectors, id * this.dimensions);
        graph.addPoint(this.scratch, id, false);
      }
      return graph;
    } catch (error) {
      graph.delete();
      throw error;
    }
  }

  distance(id, vector) {
    let distance = 0;
    for (let d = 0; d < this.dimensions; d += 1) {
      const delta = this.vectors[id * this.dimensions + d] - vector[d];
      distance += delta * delta;
    }
    return distance;
  }

  rank(ids, vector, k) {
    const best = [];
    for (const id of ids) {
      const distance = this.distance(id, vector);
      const candidate = { id, distance };
      if (best.length === k && compare(candidate, best[k - 1]) >= 0) continue;
      let position = best.length;
      while (position > 0 && compare(candidate, best[position - 1]) < 0) position -= 1;
      best.splice(position, 0, candidate);
      if (best.length > k) best.pop();
    }
    return best;
  }

  queryVector(index) {
    return this.queryVectors.subarray(index * this.dimensions, (index + 1) * this.dimensions);
  }

  search(method, query) {
    const { vector, start, end, k, ef, overfetch } = query;
    const lower = lowerBound(this.timestamps, start);
    const upper = lowerBound(this.timestamps, end);
    if (lower === upper) return [];
    if (method === "exact") return this.rank(along(lower, upper), vector, k);

    this.copyVector(vector);
    const eligible = (id) => lower <= id && id < upper;
    if (method === "post") {
      this.graph.setEfSearch(ef);
      const count = Math.min(this.timestamps.length, k * overfetch);
      const { neighbors } = this.graph.searchKnn(this.scratch, count, undefined);
      return this.rank(neighbors.filter(eligible), vector, k);
    }
    if (method === "filtered") {
      this.graph.setEfSearch(ef);
      const { neighbors } = this.graph.searchKnn(this.scratch, Math.min(k, upper - lower), eligible);
      return this.rank(neighbors, vector, k);
    }
    if (method !== "buckets") throw new Error("Unknown search method.");
    const candidates = [];
    for (const bucket of this.buckets) {
      // Skip disjoint time buckets. Use exact search for the clipped edges.
      if (bucket.end <= start || bucket.start >= end) continue;
      const left = Math.max(lower, bucket.lower);
      const right = Math.min(upper, bucket.upper);
      if (right <= left) continue;
      if (left === bucket.lower && right === bucket.upper) {
        bucket.graph.setEfSearch(ef);
        const { neighbors } = bucket.graph.searchKnn(this.scratch, Math.min(k, right - left), undefined);
        candidates.push(...neighbors);
      } else {
        candidates.push(...this.rank(along(left, right), vector, k).map(({ id }) => id));
      }
    }
    return this.rank(candidates, vector, k);
  }

  histogram(duration, count) {
    return Array.from({ length: count }, (_, i) => {
      const start = Math.floor(i * duration / count);
      const end = Math.floor((i + 1) * duration / count);
      return lowerBound(this.timestamps, end) - lowerBound(this.timestamps, start);
    });
  }
}

function quality(matches, expected) {
  if (!expected.size) return { recall: null, fill: null };
  const correct = matches.filter(({ id }) => expected.has(id)).length;
  return { recall: correct / expected.size, fill: matches.length / expected.size };
}

export function percentile(values, fraction) {
  const sorted = [...values].sort((left, right) => left - right);
  return sorted[Math.ceil(sorted.length * fraction) - 1];
}

export function compareSearches(lab, query) {
  const truth = new Set(lab.search("exact", query).map(({ id }) => id));
  const eligible = lowerBound(lab.timestamps, query.end) - lowerBound(lab.timestamps, query.start);
  const methods = METHODS.map(({ id }) => {
    const matches = lab.search(id, query);
    const times = [];
    for (let repeat = 0; repeat < 7; repeat += 1) {
      const start = performance.now();
      lab.search(id, query);
      times.push(performance.now() - start);
    }
    return {
      id, ...quality(matches, truth), p50: percentile(times, 0.5),
      matches: matches.map((match) => ({ ...match, timestamp: lab.timestamps[match.id], exact: truth.has(match.id) })),
    };
  });
  return { eligible, methods };
}

export function sweepWindows(lab, duration, config) {
  return [0.001, 0.01, 0.05, 0.25, 1].map((fraction) => {
    const totals = METHODS.map(({ id }) => ({ id, times: [], recall: 0, fill: 0 }));
    let withHits = 0;
    for (const [number, anchor] of lab.anchors.entries()) {
      const query = { ...config, ...centeredWindow(anchor, fraction, duration), vector: lab.queryVector(number) };
      const truth = new Set(lab.search("exact", query).map(({ id }) => id));
      if (truth.size) withHits += 1;
      for (const total of totals) {
        const start = performance.now();
        const hits = lab.search(total.id, query);
        total.times.push(performance.now() - start);
        const { recall, fill } = quality(hits, truth);
        total.recall += recall ?? 0;
        total.fill += fill ?? 0;
      }
    }
    return {
      fraction,
      methods: totals.map(({ id, times, recall, fill }) => ({
        id, recall: withHits ? recall / withHits : null, fill: withHits ? fill / withHits : null,
        p95: percentile(times, 0.95),
      })),
    };
  });
}
