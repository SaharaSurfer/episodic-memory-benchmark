"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const { loadScript } = require("./load.js");

// The status script alone, as the page loads it: it needs no library.
const { StatusLine } = loadScript("status.js", "StatusLine");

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

test("a redraw names the seed asked and the one the task ended on", () => {
  assert.equal(StatusLine.redrawNote("1", "10090048240918203643"),
    "backbone redrawn: seed 1 → 10090048240918203643");
});

// A saved task's comparison as the server answers it, when it matches.
const MATCHES = { matches: true, target_spec: [], evaluation_key: [] };

test("a saved task that matches its rebuild is named in the banner", () => {
  assert.deepEqual(
    plain(StatusLine.savedBanner({ name: "8-1-latest-0-answerable-0/3",
      comparison: MATCHES })),
    { hidden: false,
      text: "saved task 8-1-latest-0-answerable-0/3: matches" });
});

test("any control's answer opens no saved task, so the banner clears", () => {
  assert.deepEqual(plain(StatusLine.savedBanner(null)),
    { hidden: true, text: "" });
});

test("a saved task whose rebuild differs names each field, by its object",
  () => {
    const comparison = { matches: false, target_spec: ["selector"],
      evaluation_key: ["gold", "evidence"] };

    assert.deepEqual(
      plain(StatusLine.savedBanner({ name: "8-1-latest-0-answerable-0/3",
        comparison })),
      { hidden: false, text: "saved task 8-1-latest-0-answerable-0/3: " +
        "differs in target_spec.selector, evaluation_key.gold, " +
        "evaluation_key.evidence" });
  });

// The server's line says whether the saved task no longer builds, why it
// was unfilled or why it is refused; the bar names the task before it.
test("a saved task with no rebuild to draw is named before the server's line",
  () => {
    assert.equal(
      StatusLine.savedRefusal("8-1-latest-0-answerable-0/3",
        "no longer builds: unfilled after 1 backbone draw: 0 candidates"),
      "saved task 8-1-latest-0-answerable-0/3: no longer builds: " +
      "unfilled after 1 backbone draw: 0 candidates");
  });
