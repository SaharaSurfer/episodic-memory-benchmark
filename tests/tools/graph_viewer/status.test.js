"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const VIEWER = path.join(__dirname, "../../../tools/graph_viewer");

// The status script alone, as the page loads it: it needs no library.
function loadStatus() {
  const page = vm.createContext({});
  // A top-level const stays out of the context's globals, so hand it over.
  vm.runInContext(fs.readFileSync(path.join(VIEWER, "status.js"), "utf8") +
    "\nglobalThis.StatusLine = StatusLine;", page);
  return page.StatusLine;
}

const StatusLine = loadStatus();

// Headers in the format the server writes, which test_routes.py pins.
const FRESH = "backbone;dur=1204.6, challenge;dur=340.2";
const CACHED = 'backbone;dur=1204.6;desc="cached", ' +
  'challenge;dur=340.2;desc="cached"';

// The values come from another context, so compare them as plain JSON.
const plain = (value) => JSON.parse(JSON.stringify(value));

test("a fresh header gives each step's milliseconds, not cached", () => {
  assert.deepEqual(plain(StatusLine.serverTiming(FRESH)),
    { spent: { backbone: 1204.6, challenge: 340.2 }, cached: false });
});

test("a cached header gives the same milliseconds, cached", () => {
  assert.deepEqual(plain(StatusLine.serverTiming(CACHED)),
    { spent: { backbone: 1204.6, challenge: 340.2 }, cached: true });
});

test("no header gives no steps", () => {
  assert.deepEqual(plain(StatusLine.serverTiming(null)),
    { spent: {}, cached: false });
});

test("the line gives seconds from one second, else milliseconds", () => {
  const line = StatusLine.timingLine({
    server: StatusLine.serverTiming(FRESH),
    drawn: 179.6,
    faults: { before: 5, after: 1 },
  });

  assert.equal(line, "backbone 1.20 s · challenge 340 ms · drawn 180 ms · " +
    "untangle 4 fixed / 1 left");
});

test("the line marks the server's figures cached, not the drawing's", () => {
  const line = StatusLine.timingLine({
    server: StatusLine.serverTiming(CACHED),
    drawn: 1000,
    faults: { before: 0, after: 0 },
  });

  assert.equal(line, "backbone 1.20 s (cached) · " +
    "challenge 340 ms (cached) · drawn 1.00 s · untangle 0 fixed / 0 left");
});

test("a scenario's line has no challenge figure", () => {
  const line = StatusLine.timingLine({
    server: StatusLine.serverTiming("backbone;dur=12.0"),
    drawn: 3,
    faults: { before: 0, after: 0 },
  });

  assert.equal(line, "backbone 12 ms · drawn 3 ms · untangle 0 fixed / 0 left");
});
