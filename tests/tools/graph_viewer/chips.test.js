"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const vm = require("node:vm");
const { loadScript } = require("./load.js");

// The chips script alone, as the page loads it: it needs no library.
const loadChips = () => loadScript("chips.js", "TopChips");
const { TopChips } = loadChips();

// A num_sessions level, plain data: these tests read no config, so it is
// not the Python tests' LEVEL.
const SESSIONS = 8;
// A cell as the challenge export writes it.
const CELL = { versions: 3, mode: "dated", lures: 1, status: "conflicting",
  hops: 1 };

test("the backbone chip gives the pack and the seed, then the sessions",
  () => {
    const meta = { pack: "finance", seed: 958577, num_sessions: SESSIONS };

    assert.equal(TopChips.backboneText(meta),
      `finance · seed 958577 │ ${SESSIONS} sessions`);
  });

test("the challenge chip gives the task seed, then the cell's levels", () => {
  assert.equal(TopChips.challengeText("7", CELL, 1),
    "task 7 │ v3 · dated · L1 · conflicting · h1");
});

test("the challenge chip gives draws above 1 beside the task seed", () => {
  assert.equal(TopChips.challengeText("197956", CELL, 5),
    "task 197956 · 5 draws │ v3 · dated · L1 · conflicting · h1");
});

test("the challenge chip says none with no challenge", () => {
  assert.equal(TopChips.challengeText(null, null, 1), "none");
});

// The seed a die draws when the page's random number is this one.
function seedAt(random) {
  const page = loadChips();
  vm.runInContext(`Math.random = () => ${random};`, page);
  return page.TopChips.freshSeed();
}

test("a die draws a whole number from 0 to 999999", () => {
  assert.equal(seedAt(0), "0");
  assert.equal(seedAt(0.5), "500000");
  assert.equal(seedAt(0.9999999), "999999");
});

// Two chips, each with its popover, closed, as the page holds them. What
// takes the focus goes into the log, by the chip's name.
function twoChips() {
  const log = [];
  const pair = (name) => {
    const field = { focus: () => log.push(`${name} field`) };
    return {
      chip: { expanded: "false", focus: () => log.push(`${name} chip`),
        setAttribute(attribute, value) {
          if (attribute === "aria-expanded") this.expanded = value;
        } },
      pop: { hidden: true, querySelector: () => field },
    };
  };
  const pairs = [pair("backbone"), pair("challenge")];
  let discards = 0;
  const pops = TopChips.popovers(pairs, () => discards++);
  return { pops, log, discards: () => discards,
    backbone: pairs[0], challenge: pairs[1] };
}

const isOpen = ({ chip, pop }) => !pop.hidden && chip.expanded === "true";
const isClosed = ({ chip, pop }) => pop.hidden && chip.expanded === "false";

test("a chip opens its popover with the focus in its first field", () => {
  const { pops, log, backbone, challenge } = twoChips();

  pops.toggle(backbone.chip);

  assert.ok(isOpen(backbone));
  assert.ok(isClosed(challenge));
  assert.deepEqual(log, ["backbone field"]);
});

test("a chip opening its popover closes the other, discarding it", () => {
  const { pops, discards, backbone, challenge } = twoChips();
  pops.toggle(backbone.chip);

  pops.toggle(challenge.chip);

  assert.ok(isClosed(backbone));
  assert.ok(isOpen(challenge));
  assert.equal(discards(), 2);
});

test("a chip closes its own popover when it is open", () => {
  const { pops, backbone } = twoChips();
  pops.toggle(backbone.chip);

  pops.toggle(backbone.chip);

  assert.ok(isClosed(backbone));
});

test("Esc closes the open popover, discarding it, and focuses its chip", () => {
  const { pops, log, discards, challenge } = twoChips();
  pops.toggle(challenge.chip);
  const before = discards();

  assert.equal(pops.escape(), true);

  assert.ok(isClosed(challenge));
  assert.equal(discards(), before + 1);
  assert.deepEqual(log, ["challenge field", "challenge chip"]);
});

test("Esc with no popover open is left to the page", () => {
  const { pops, discards } = twoChips();

  assert.equal(pops.escape(), false);

  assert.equal(discards(), 0);
});

test("closing for Load or Build keeps what the form says", () => {
  const { pops, discards, backbone } = twoChips();
  pops.toggle(backbone.chip);
  const before = discards();

  pops.close();

  assert.ok(isClosed(backbone));
  assert.equal(discards(), before);
});

// A cell as the list route writes it: its six levels by name.
const listedCell = (versions) => ({ num_sessions: SESSIONS, versions,
  mode: "latest", lures: 0, status: "answerable", hops: 0 });

// The list route's answer for a batch of seed 7: two cells, the second's
// tasks unfilled; complete unless said otherwise.
function listing({ complete = true, tasks = null } = {}) {
  return { batch_seed: 7, complete, tasks: tasks ?? [
    { cell: listedCell(1), index: 0, filled: true },
    { cell: listedCell(1), index: 1, filled: true },
    { cell: listedCell(2), index: 0, filled: false },
    { cell: listedCell(2), index: 1, filled: false },
  ] };
}

// A fetch answering every request with the status and body, noting what it
// was asked.
function answering(status, body) {
  const asked = [];
  const fetch = async (target) => {
    asked.push(target);
    const text = typeof body === "string" ? body : JSON.stringify(body);
    return { ok: status === 200, status, statusText: "Bad Request",
      text: async () => text, json: async () => JSON.parse(text) };
  };
  return { fetch, asked };
}

test("a task is named by its cell's levels in axis order and its index",
  () => {
    assert.equal(TopChips.taskName(listedCell(2), 1),
      `${SESSIONS}-2-latest-0-answerable-0/1`);
  });

test("a batch lists its tasks by cell, then by index", async () => {
  const { fetch } = answering(200, listing());

  const shown = await TopChips.listBatch("/runs/b7", fetch);

  // The view crosses from the script's context: compare it as plain data.
  const groups = JSON.parse(JSON.stringify(shown.groups));
  assert.deepEqual(groups.map(({ name, tasks }) =>
    [name, tasks.map(({ index }) => index)]), [
    [`${SESSIONS}-1-latest-0-answerable-0`, [0, 1]],
    [`${SESSIONS}-2-latest-0-answerable-0`, [0, 1]],
  ]);
});

test("an unfilled task is marked in the list, a filled one is not",
  async () => {
    const { fetch } = answering(200, listing());

    const { groups } = await TopChips.listBatch("/runs/b7", fetch);

    const [filled, unfilled] = [groups[0].tasks[0], groups[1].tasks[1]];
    assert.equal(filled.filled, true);
    assert.equal(filled.title, `task ${SESSIONS}-1-latest-0-answerable-0/0`);
    assert.equal(unfilled.filled, false);
    assert.equal(unfilled.title,
      `task ${SESSIONS}-2-latest-0-answerable-0/1: ` +
      "unfilled, no backbone took it");
  });

test("a complete batch's note gives its seed and its tasks", async () => {
  const { fetch } = answering(200, listing());

  const shown = await TopChips.listBatch("/runs/b7", fetch);

  assert.equal(shown.error, false);
  assert.equal(shown.note, "batch seed 7 · 4 tasks, 2 unfilled");
  assert.equal(shown.chip, "b7 · 4 tasks");
});

test("an incomplete batch's note says so", async () => {
  const tasks = [{ cell: listedCell(1), index: 0, filled: true }];
  const { fetch } = answering(200, listing({ complete: false, tasks }));

  const shown = await TopChips.listBatch("runs/b7/", fetch);

  assert.equal(shown.note,
    "batch seed 7 · incomplete: 1 task written so far");
  assert.equal(shown.chip, "b7 · 1 task · incomplete");
});

test("the list asks the list route for the path as typed", async () => {
  const { fetch, asked } = answering(200, listing());

  await TopChips.listBatch("/runs/a b&c", fetch);

  assert.deepEqual(asked, ["/tasks?dir=%2Fruns%2Fa%20b%26c"]);
});

test("a refusal's text is shown under the field, with no tasks", async () => {
  const { fetch } = answering(400, "/runs/b7: no batch here\n");

  const shown = await TopChips.listBatch("/runs/b7", fetch);

  assert.equal(shown.error, true);
  assert.equal(shown.note, "/runs/b7: no batch here");
  assert.equal(shown.groups.length, 0);
  assert.equal(shown.chip, "none");
});

test("a server out of reach is shown as a refusal", async () => {
  const fetch = async () => {
    throw new Error("Failed to fetch");
  };

  const shown = await TopChips.listBatch("/runs/b7", fetch);

  assert.equal(shown.error, true);
  assert.equal(shown.note, "Failed to fetch");
});

test("an empty path lists nothing and asks for nothing", async () => {
  const { fetch, asked } = answering(200, listing());

  const shown = await TopChips.listBatch("  ", fetch);

  assert.deepEqual(asked, []);
  assert.equal(shown.error, false);
  assert.equal(shown.note, "");
  assert.equal(shown.groups.length, 0);
  assert.equal(shown.chip, "none");
});
