"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const { loadScript } = require("./load.js");

// The address script alone, as the page loads it, with the browser's
// URLSearchParams.
const { PageAddress } = loadScript("address.js", "PageAddress",
  { URLSearchParams });

// A cell as the challenge export writes it.
const CELL = { versions: 3, mode: "dated", lures: 1, status: "conflicting",
  hops: 1 };
const CELL_QUERY = "versions=3&mode=dated&lures=1&status=conflicting&hops=1";
// A backbone's meta as the page parses it: a seed past 2^53 stays text.
const META = { pack: "finance", seed: "10090048240918203643", num_sessions: 8,
  levels: [8, 20, 32] };

// What a task's form says, every field blank.
const BLANK = { seed: "", level: "", taskSeed: "", draws: "",
  levelOf: () => "" };

test("a backbone's query leaves out what is blank", () => {
  assert.equal(String(PageAddress.scenarioQuery("7", "8")),
    "seed=7&num_sessions=8");
  assert.equal(String(PageAddress.scenarioQuery("", "")), "");
});

test("a task's query names its backbone, task seed, levels and draws", () => {
  const query = PageAddress.taskQuery({ seed: "7", level: "8",
    taskSeed: "3", draws: "5", levelOf: (axis) => String(CELL[axis]) });

  assert.equal(String(query),
    `seed=7&num_sessions=8&task_seed=3&${CELL_QUERY}&draws=5`);
});

test("a task's query leaves out what is blank", () => {
  assert.equal(String(PageAddress.taskQuery(BLANK)), "");
});

test("a task's query leaves out draws at 1, however written", () => {
  for (const draws of ["1", "01"]) {
    assert.equal(String(PageAddress.taskQuery({ ...BLANK, draws })), "");
  }
});

test("a task's query keeps draws that are not a number, for the server to " +
  "refuse", () => {
  assert.equal(String(PageAddress.taskQuery({ ...BLANK, draws: "two" })),
    "draws=two");
});

test("the challenge on screen is asked again on another backbone", () => {
  const shown = { taskSeed: "3", cell: CELL, draws: 5 };

  assert.equal(String(PageAddress.challengeOn("9", "20", shown)),
    `seed=9&num_sessions=20&task_seed=3&${CELL_QUERY}&draws=5`);
});

test("a backbone's address holds its seed and sessions alone", () => {
  const drawn = { meta: META, taskSeed: null, cell: null, draws: null };

  assert.equal(String(PageAddress.addressOf(drawn)),
    "seed=10090048240918203643&num_sessions=8");
});

test("a challenge's address adds its task seed, levels and draws", () => {
  const drawn = { meta: META, taskSeed: "3", cell: CELL, draws: 5 };

  assert.equal(String(PageAddress.addressOf(drawn)),
    `seed=10090048240918203643&num_sessions=8&task_seed=3&${CELL_QUERY}` +
    "&draws=5");
});

test("a challenge's address leaves out draws at 1", () => {
  const drawn = { meta: META, taskSeed: "3", cell: CELL, draws: 1 };

  assert.equal(String(PageAddress.addressOf(drawn)),
    `seed=10090048240918203643&num_sessions=8&task_seed=3&${CELL_QUERY}`);
});

test("a seed is read as the server reads it", () => {
  assert.equal(PageAddress.readSeed("007"), "7");
  assert.equal(PageAddress.readSeed("18446744073709551615"),
    "18446744073709551615");
});

test("no seed asked is the server's seed 0", () => {
  assert.equal(PageAddress.readSeed(null), "0");
});

test("draws are read as the server reads them, 1 when none are asked", () => {
  assert.equal(PageAddress.readDraws("05"), 5);
  assert.equal(PageAddress.readDraws(null), 1);
});

test("a saved task's query names its batch, its cell's levels and its index",
  () => {
    const cell = { num_sessions: 8, ...CELL };

    assert.equal(String(PageAddress.savedQuery("/runs/b 1", cell, 4)),
      "dir=%2Fruns%2Fb+1&num_sessions=8&" + CELL_QUERY + "&index=4");
  });
