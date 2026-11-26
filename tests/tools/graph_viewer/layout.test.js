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

const { layout, SESSION_BOX, ringSlots, placeSessions, sessionTouches,
  MENTION_PULL, LINK_CLEAR } =
  loadLayout();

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

  const at = layout(entities, links, []);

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

// The distance from a point to the segment a to b: a copy of the layout's
// own, so a mistake in that formula would pass here too.
function toSegment(p, a, b) {
  const dx = b.x - a.x, dy = b.y - a.y, len = dx * dx + dy * dy;
  const t = Math.max(0, Math.min(1,
    len ? ((p.x - a.x) * dx + (p.y - a.y) * dy) / len : 0));
  return Math.hypot(p.x - a.x - t * dx, p.y - a.y - t * dy);
}

test("no session box covers a ring, a link or another box", () => {
  // Three entities in a chain of links and four sessions, three of which
  // touched them in overlapping ways and one of which touched nothing.
  const values = (entity, k) =>
    Array.from({ length: k }, (_, i) => `${entity}:v${i}`);
  const entities = [
    { id: "a", values: values("a", 8) },
    { id: "b", values: values("b", 14) },
    { id: "c", values: values("c", 5) },
  ];
  const links = [{ source: "a", target: "b" }, { source: "c", target: "b" }];
  const touched = (...ids) => ids.map((entity) => ({ entity, w: 1 }));
  const sessions = [
    { id: "s1", touched: touched("a", "b") },
    { id: "s2", touched: touched("b") },
    { id: "s3", touched: touched("b", "c") },
    { id: "s4", touched: touched() },
  ];
  // A box reaches this far from its centre at its corners.
  const reach = Math.hypot(SESSION_BOX.w, SESSION_BOX.h) / 2;

  const at = layout(entities, links, sessions);

  for (const s of sessions) {
    const p = at[s.id];
    for (const e of entities) {
      const c = at[e.id];
      const r = Math.max(...e.values.map((v) =>
        Math.hypot(at[v].x - c.x, at[v].y - c.y)));
      assert.ok(Math.hypot(p.x - c.x, p.y - c.y) >= r + reach);
    }
    for (const l of links) {
      assert.ok(toSegment(p, at[l.source], at[l.target]) >= reach);
    }
    for (const o of sessions) {
      if (o === s) continue;
      const q = at[o.id];
      assert.ok(Math.abs(p.x - q.x) >= SESSION_BOX.w ||
        Math.abs(p.y - q.y) >= SESSION_BOX.h);
    }
  }
});

// Placement alone, on entities set by hand rather than by physics: each is
// a disc of radius 30, and no link lines are drawn.
const disc = (x, y) => ({ x, y, r: 30 });
const discsAt = (at) => Object.values(at).map((p) => disc(p.x, p.y));
const far = (p, q) => Math.hypot(p.x - q.x, p.y - q.y);

test("a session goes beside the entity it touched", () => {
  const at = { a: { x: 0, y: 0 }, b: { x: 240, y: 0 } };
  const s = { id: "s", touched: [{ entity: "b", w: 1 }] };

  const { s: p } = placeSessions([s], at, discsAt(at), []);

  assert.ok(far(p, at.b) < far(p, at.a));
});

test("a session goes nearer the entity it pulls on harder", () => {
  const at = { a: { x: 0, y: 0 }, b: { x: 240, y: 0 } };
  const s = { id: "s", touched: [{ entity: "a", w: 1 },
    { entity: "b", w: 3 }] };

  const { s: p } = placeSessions([s], at, discsAt(at), []);

  assert.ok(far(p, at.b) < far(p, at.a));
});

test("the session that touched most takes the spot both want", () => {
  // Both want the gap between a and b; the busy one also touched c, which
  // pulls too weakly to move it from there.
  const at = { a: { x: 0, y: 0 }, b: { x: 120, y: 0 },
    c: { x: 60, y: -240 } };
  const pulls = (...pairs) => pairs.map(([entity, w]) => ({ entity, w }));
  const one = { id: "one", touched: pulls(["a", 1], ["b", 1]) };
  const busy = { id: "busy", touched: pulls(["a", 1], ["b", 1], ["c", 0.3]) };
  const discs = discsAt(at);
  const alone = (s) => placeSessions([s], at, discs, [])[s.id];
  assert.deepEqual(alone(one), alone(busy));

  // Listed second, so only the order of placement puts it first.
  const placed = placeSessions([one, busy], at, discs, []);

  assert.deepEqual(placed.busy, alone(busy));
  assert.notDeepEqual(placed.one, alone(one));
});

test("a session that touched nothing goes to the top left", () => {
  const at = { a: { x: 0, y: 0 }, b: { x: 240, y: 120 } };
  const discs = discsAt(at);

  const { s: p } = placeSessions([{ id: "s", touched: [] }], at, discs, []);

  for (const d of discs) {
    assert.ok(p.x < d.x - d.r && p.y < d.y - d.r);
  }
});

test("a session with no free spot keeps the place physics gave it", () => {
  // One entity whose disc covers every spot the grid offers.
  const at = { a: { x: 0, y: 0 }, s: { x: 7, y: 9 } };
  const s = { id: "s", touched: [{ entity: "a", w: 1 }] };

  const placed = placeSessions([s], at, [{ x: 0, y: 0, r: 1000 }], []);

  assert.deepEqual(placed.s, at.s);
});

test("a session pulls an entity it only re-said more weakly", () => {
  // Session 1 made a and b; session 2 gave a a new value, having re-said one
  // of its old ones first; session 3 re-said a value of each and made c
  // with no value of its own, as a link alone makes an entity.
  const D = {
    sessions: [{ index: 1 }, { index: 2 }, { index: 3 }],
    entities: [{ id: "a", session: 1 }, { id: "b", session: 1 },
      { id: "c", session: 3 }],
    values: [
      { id: "a1", entity: "a", session: 1, said_in: [2, 3] },
      { id: "a2", entity: "a", session: 2, said_in: [] },
      { id: "b1", entity: "b", session: 1, said_in: [3] },
    ],
  };

  // Rebuilt here, as the script's objects fail a strict compare with ours.
  const pulls = Object.fromEntries(sessionTouches(D).map((s) =>
    [s.id, Object.fromEntries(s.touched.map((t) => [t.entity, t.w]))]));

  assert.deepEqual(pulls, {
    "ses:1": { a: 1, b: 1 },
    "ses:2": { a: 1 },
    "ses:3": { a: MENTION_PULL, b: MENTION_PULL, c: 1 },
  });
  assert.ok(pulls["ses:3"].a < pulls["ses:2"].a);
});
