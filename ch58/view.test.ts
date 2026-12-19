// Recorded events in, the view out: node --test view.test.ts
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import type { ServerEvent } from "./sse.ts";
import { empty, reduce } from "./view.ts";

const file = new URL("events.json", import.meta.url);
const json = readFileSync(file, "utf8");      // recorded in 58.2
const recorded: ServerEvent[] = JSON.parse(json);

test("a refund waits for a person", () => {
  const view = recorded.slice(0, 4).reduce(reduce, empty());
  assert.deepEqual(view.calls.map((c) => `${c.name} ${c.status}`),
                   ["get_order done", "refund_order running"]);
  assert.equal(view.waiting[0].name, "refund_order");
});

test("pieces of text join per message", () => {
  const view = recorded.slice(4).reduce(reduce, empty());
  assert.deepEqual(Object.values(view.text), ["I have refunded"]);
});

test("the old view stays as it was", () => {
  const before = empty();
  reduce(before, recorded[0]);
  assert.deepEqual(before, empty());
});
