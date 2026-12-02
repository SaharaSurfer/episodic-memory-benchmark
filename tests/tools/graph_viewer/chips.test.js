"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const vm = require("node:vm");
const { loadScript } = require("./load.js");

// The chips script alone, as the page loads it: it needs no library.
const loadChips = () => loadScript("chips.js", "TopChips");
const { TopChips } = loadChips();

// A cell as the challenge export writes it.
const CELL = { versions: 3, mode: "dated", lures: 1, status: "conflicting",
  hops: 1 };

test("the backbone chip names the pack, the seed and the sessions", () => {
  const meta = { pack: "finance", seed: 7, num_sessions: 8 };

  assert.equal(TopChips.backboneText(meta), "finance · seed 7 · 8 sessions");
});

test("the challenge chip gives the task seed first, then the cell", () => {
  assert.equal(TopChips.challengeText("7", CELL),
    "task 7 · v3 · dated · L1 · conflicting · h1");
});

test("the challenge chip says none with no challenge", () => {
  assert.equal(TopChips.challengeText(null, null), "none");
});

test("a task seed is read as the server reads it", () => {
  assert.equal(TopChips.readTaskSeed("007"), "7");
  assert.equal(TopChips.readTaskSeed("18446744073709551615"),
    "18446744073709551615");
});

test("no task seed asked is the server's task seed 0", () => {
  assert.equal(TopChips.readTaskSeed(null), "0");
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
