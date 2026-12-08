import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";
import factory from "../node_modules/hnswlib-wasm-static/lib/hnswlib.mjs";
import { DAY, METHODS, SearchLab, centeredWindow, compareSearches, sweepWindows } from "../public/search.js";

// With the wasm bytes supplied explicitly, the web build can run in Node for tests.
globalThis.window = {};
const wasmBinary = await readFile(new URL("../node_modules/hnswlib-wasm-static/lib/hnswlib.wasm", import.meta.url));
const library = await factory({ wasmBinary });

function example() {
  return new SearchLab(library, {
    dimensions: 1,
    timestamps: Uint32Array.from([0, DAY, 2 * DAY, 8 * DAY, 9 * DAY]),
    vectors: Float32Array.from([0, 0, 3, 8, 0]),
    queryVectors: Float32Array.from([0, 3]),
    anchors: [DAY, 2 * DAY],
  }, 42);
}

const config = { vector: [0], start: DAY, end: 9 * DAY, k: 3, ef: 32, overfetch: 1 };

test("WebAssembly HNSW strategies respect a half-open window across buckets", (t) => {
  const lab = example();
  t.after(() => lab.close());
  const ids = (method) => lab.search(method, config).map(({ id }) => id);
  assert.deepEqual(ids("exact"), [1, 2, 3]);
  assert.deepEqual(ids("filtered"), [1, 2, 3]);
  assert.deepEqual(ids("buckets"), [1, 2, 3]);
  assert.deepEqual(ids("post"), [1]);
});

test("sparse and empty windows keep the exact recall denominator", (t) => {
  const lab = example();
  t.after(() => lab.close());
  const sparse = compareSearches(lab, { ...config, start: DAY, end: DAY + 1 });
  assert.equal(sparse.eligible, 1);
  assert.equal(sparse.methods.find(({ id }) => id === "filtered").recall, 1);
  const empty = compareSearches(lab, { ...config, start: DAY + 1, end: 2 * DAY });
  assert.equal(empty.eligible, 0);
  assert.ok(empty.methods.every(({ recall, matches }) => recall === null && matches.length === 0));
});

test("window sweep covers five widths and all four strategies", (t) => {
  const lab = example();
  t.after(() => lab.close());
  assert.deepEqual(centeredWindow(1, 0.25, 100), { start: 0, end: 25 });
  const sweep = sweepWindows(lab, 10 * DAY, config);
  assert.equal(sweep.length, 5);
  for (const group of sweep) {
    assert.deepEqual(group.methods.map(({ id }) => id), METHODS.map(({ id }) => id));
    assert.equal(group.methods[0].recall, 1);
    assert.ok(group.methods.every(({ p95 }) => Number.isFinite(p95)));
  }
});
