"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const VIEWER = path.join(__dirname, "../../../tools/graph_viewer");

// The page's scripts, run in the order the page loads them. The library's
// animation loop needs timers even with animation off.
function loadLayout() {
  const page = vm.createContext({ setTimeout, clearTimeout, setInterval,
    clearInterval });
  page.window = page;
  for (const file of ["vendor/cytoscape.min.js", "vendor/layout-base.js",
    "vendor/cose-base.js", "vendor/cytoscape-fcose.js"]) {
    vm.runInContext(fs.readFileSync(path.join(VIEWER, file), "utf8"), page);
  }
  vm.runInContext("cytoscape.use(cytoscapeFcose);", page);
  // A top-level const stays out of the context's globals, so hand it over.
  vm.runInContext(fs.readFileSync(path.join(VIEWER, "layout.js"), "utf8") +
    "\nglobalThis.GraphLayout = GraphLayout;", page);
  return page.GraphLayout;
}

const { layout, ringSlots, LINK_CLEAR } = loadLayout();

// The distance along a ring of radius r between two angles.
function arc(r, a, b) {
  const d = Math.abs(a - b) % (2 * Math.PI);
  return Math.min(d, 2 * Math.PI - d) * r;
}

test("a ring without links seats exactly its values", () => {
  const { angles } = ringSlots(5, []);

  assert.equal(angles.length, 5);
  assert.equal(new Set(angles).size, 5);
});

test("no slot sits within the clearance of a link", () => {
  const links = [0, 2, 2.2, 4];

  const { r, angles } = ringSlots(12, links);

  assert.equal(angles.length, 12);
  for (const a of angles) {
    for (const l of links) assert.ok(arc(r, a, l) >= LINK_CLEAR);
  }
});

test("a ring crowded by links grows until its values fit", () => {
  const { r: free } = ringSlots(12, []);
  const crowded = Array.from({ length: 12 }, (_, i) => i / 12 * 2 * Math.PI);

  const { r } = ringSlots(12, crowded);

  assert.ok(r > free);
});

test("each value keeps clear of its own entity's links", () => {
  // A hub with two linked entities, so each ring has a link line to clear.
  const values = (entity, k) =>
    Array.from({ length: k }, (_, i) => `${entity}:v${i}`);
  const entities = [
    { id: "hub", values: values("hub", 10) },
    { id: "a", values: values("a", 6) },
    { id: "b", values: values("b", 6) },
  ];
  const links = [{ source: "a", target: "hub" },
    { source: "b", target: "hub" }];
  const partners = { hub: ["a", "b"], a: ["hub"], b: ["hub"] };

  const at = layout(entities, links);

  for (const e of entities) {
    const c = at[e.id];
    for (const v of e.values) {
      const p = at[v], r = Math.hypot(p.x - c.x, p.y - c.y);
      const angle = Math.atan2(p.y - c.y, p.x - c.x);
      for (const other of partners[e.id]) {
        const line = Math.atan2(at[other].y - c.y, at[other].x - c.x);
        // Rounding in the positions costs a hair of the clearance.
        assert.ok(arc(r, angle, line) >= LINK_CLEAR - 1e-6);
      }
    }
  }
});
