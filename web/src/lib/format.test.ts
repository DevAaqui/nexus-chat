import assert from "node:assert/strict";
import { test } from "node:test";

import { formatBytes, formatCost, formatMs } from "./format.ts";

test("formatCost", () => {
  assert.equal(formatCost(null), "cost n/a");
  assert.equal(formatCost(0), "$0");
  assert.equal(formatCost(0.00001), "<$0.0001");
  assert.equal(formatCost(0.0042), "$0.0042");
  assert.equal(formatCost(0.125), "$0.125");
});

test("formatMs and formatBytes", () => {
  assert.equal(formatMs(250), "250 ms");
  assert.equal(formatMs(1530), "1.5 s");
  assert.equal(formatMs(null), "–");
  assert.equal(formatBytes(512), "512 B");
  assert.equal(formatBytes(2048), "2.0 KB");
});
