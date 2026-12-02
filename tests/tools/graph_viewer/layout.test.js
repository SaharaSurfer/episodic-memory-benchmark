"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const vm = require("node:vm");
const { runScript } = require("./load.js");

// The page's scripts, run in the order the page loads them. The library's
// animation loop needs timers even with animation off.
function loadScripts() {
  const page = vm.createContext({ setTimeout, clearTimeout, setInterval,
    clearInterval });
  page.window = page;
  for (const file of ["vendor/cytoscape.min.js", "vendor/layout-base.js",
    "vendor/cose-base.js", "vendor/cytoscape-fcose.js"]) {
    runScript(page, file);
  }
  vm.runInContext("cytoscape.use(cytoscapeFcose);", page);
  runScript(page, "picture.js", "GraphPicture");
  runScript(page, "layout.js", "GraphLayout");
  return page;
}

const { GraphLayout, GraphPicture } = loadScripts();
const { layout, sessionBox, SESSION_BOX, DATED_BOX, ringSlots, placeSessions, fillFrame, untangle,
  LINK_CLEAR, THROUGH_SLACK, OVERLAP_SLACK, OVERLAP_COST, fitInto } = GraphLayout;

// Any canvas, for the tests that don't look at the picture's shape.
const CANVAS = { w: 1600, h: 1000 };
// A wide and a tall canvas, for the tests that do.
const WIDE = { w: 1600, h: 900 };
const TALL = { w: 500, h: 1000 };

// The distance along a ring of radius r between two angles.
function arc(r, a, b) {
  const d = Math.abs(a - b) % (2 * Math.PI);
  return Math.min(d, 2 * Math.PI - d) * r;
}

const far = (p, q) => Math.hypot(p.x - q.x, p.y - q.y);

// The distance from a point to the segment a to b: a copy of the layout's
// own, so a mistake in that formula would pass here too.
function toSegment(p, a, b) {
  const dx = b.x - a.x, dy = b.y - a.y, len = dx * dx + dy * dy;
  const t = Math.max(0, Math.min(1,
    len ? ((p.x - a.x) * dx + (p.y - a.y) * dy) / len : 0));
  return Math.hypot(p.x - a.x - t * dx, p.y - a.y - t * dy);
}

// Whether the open segments a to b and c to d cross: the same test as the
// layout's own, so a mistake in that formula would pass here too.
function segmentsCross(a, b, c, d) {
  const side = (p, q, r) =>
    Math.sign((q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x));
  return side(a, b, c) * side(a, b, d) < 0 &&
    side(c, d, a) * side(c, d, b) < 0;
}

// --- ringSlots ---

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

// --- placeSessions ---

// Placement alone, on entities set by hand rather than by the force stage:
// each is a disc of radius 30, and no link lines are drawn.
const disc = (x, y) => ({ x, y, r: 30 });
const discsAt = (at) => Object.values(at).map((p) => disc(p.x, p.y));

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

test("a session with no free spot keeps the place the force stage gave it",
  () => {
    // One entity whose disc covers every spot the grid offers.
    const at = { a: { x: 0, y: 0 }, s: { x: 7, y: 9 } };
    const s = { id: "s", touched: [{ entity: "a", w: 1 }] };

    const placed = placeSessions([s], at, [{ x: 0, y: 0, r: 1000 }], []);

    assert.deepEqual(placed.s, at.s);
  });

// --- fillFrame ---

// Points along a slanted line, a little scattered off it, so the picture
// has a long axis that lies along neither side of the canvas. A disc keeps
// its size while the plane stretches, so only for points does the box land
// exactly on the canvas's proportions; larger discs end near them.
const slanted = Array.from({ length: 9 }, (_, i) => ({ id: "e" + i,
  x: 60 * i, y: 35 * i + (i % 2 ? 25 : -25), r: 0 }));

// The width over the height of the box around the discs placed at `at`.
function proportions(discs, at) {
  const span = (k) => Math.max(...discs.map((d) => at[d.id][k] + d.r)) -
    Math.min(...discs.map((d) => at[d.id][k] - d.r));
  return span("x") / span("y");
}

// A cross of four discs, its long arm along x and its short one along y.
const arm = (id, x, y) => ({ id, x, y, r: 20 });
const cross = [arm("left", -200, 0), arm("top", 0, 20),
  arm("bottom", 0, -20), arm("right", 200, 0)];

for (const [shape, canvas] of [["wide", WIDE], ["tall", TALL]]) {
  test(`the long axis comes to lie along a ${shape} canvas's long side`,
    () => {
      // The cross turned a radian about a far-off point.
      const cos = Math.cos(1), sin = Math.sin(1);
      const turned = cross.map((d) => ({ ...d,
        x: 500 + d.x * cos - d.y * sin, y: -300 + d.x * sin + d.y * cos }));

      const at = fillFrame(turned, canvas);

      // The long arm's ends share a height on a wide canvas, a column on a
      // tall one; it is centred on the origin, so that height or column is 0.
      const across = shape === "wide" ? "y" : "x";
      assert.ok(Math.abs(at.left[across]) < 1e-6);
      assert.ok(Math.abs(at.right[across]) < 1e-6);
    });

  test(`the picture takes a ${shape} canvas's proportions`, () => {
    const at = fillFrame(slanted, canvas);

    assert.ok(Math.abs(proportions(slanted, at) - canvas.w / canvas.h) <
      1e-9);
  });
}

test("the picture is stretched more than it is squeezed", () => {
  // The cross is far wider than a square canvas and already lies flat: its
  // width is squeezed and its height stretched, the latter more.
  const dist = (at, a, b) => far(at[a], at[b]);

  const at = fillFrame(cross, { w: 800, h: 800 });

  // Each as a share of its distance before: 400 across, 40 up and down.
  const squeeze = dist(at, "left", "right") / 400;
  const stretch = dist(at, "top", "bottom") / 40;
  assert.ok(squeeze < 1);
  assert.ok(stretch > 1 / squeeze);
});

test("one or two entities, too few to have a shape, stay where they are",
  () => {
    // Their box can have no height, which no stretch could fix.
    const two = slanted.slice(0, 2);

    const at = fillFrame(two, WIDE);

    // Copied, as the script's objects fail a strict compare with ours.
    for (const d of two) {
      assert.deepEqual({ ...at[d.id] }, { x: d.x, y: d.y });
    }
  });

// --- untangle ---

// Discs of one size, so each test's geometry is read off its coordinates:
// a link must pass more than R - THROUGH_SLACK from another disc's centre,
// and two centres must be more than 2R - OVERLAP_SLACK apart.
const R = 20;
const ent = (id, x, y) => ({ id, x, y, r: R });
const link = (source, target) => ({ source, target });

test("a crossing counts as one fault, and is undone", () => {
  const discs = [ent("a", -100, 0), ent("b", 100, 0), ent("c", 0, -100),
    ent("d", 0, 100)];

  const { at, before, after } =
    untangle(discs, [link("a", "b"), link("c", "d")]);

  assert.equal(before, 1);
  assert.equal(after, 0);
  assert.ok(!segmentsCross(at.a, at.b, at.c, at.d));
});

test("a link running through another entity's ring is moved off it", () => {
  // c sits on the line from a to b and has no link of its own.
  const discs = [ent("a", -150, 0), ent("b", 150, 0), ent("c", 0, 5)];

  const { at, before, after } = untangle(discs, [link("a", "b")]);

  assert.equal(before, 1);
  assert.equal(after, 0);
  assert.ok(toSegment(at.c, at.a, at.b) >= R - THROUGH_SLACK);
});

test("two overlapping rings are parted", () => {
  const discs = [ent("a", 0, 0), ent("b", 30, 0)];

  const { at, before, after } = untangle(discs, [link("a", "b")]);

  assert.equal(before, OVERLAP_COST);
  assert.equal(after, 0);
  assert.ok(far(at.a, at.b) >= 2 * R - OVERLAP_SLACK);
});

test("an entity moves together with the leaves hanging off it", () => {
  // h, with leaves l1 and l2, is linked into the chain m to k; o, linked to
  // nothing, overlaps h, so h must move, and only around k.
  const discs = [ent("m", -100, 0), ent("k", 0, 0), ent("h", 100, 0),
    ent("l1", 100, 80), ent("l2", 100, -80), ent("o", 120, 20)];
  const links = [link("m", "k"), link("k", "h"), link("h", "l1"),
    link("h", "l2")];

  const { at, after } = untangle(discs, links);

  assert.equal(after, 0);
  assert.notDeepEqual({ ...at.h }, { x: 100, y: 0 });
  for (const [leaf, dy] of [["l1", 80], ["l2", -80]]) {
    assert.ok(Math.abs(at[leaf].x - at.h.x) < 1e-9);
    assert.ok(Math.abs(at[leaf].y - at.h.y - dy) < 1e-9);
  }
});

test("an entity no spot would improve stays where it is", () => {
  // c, linked to nothing, sits on hub b, so b's links to its leaves a1 and
  // a2 run through c wherever the leaves go, and b, whose only neighbours
  // are its own leaves, has no spot to try.
  const discs = [ent("b", 0, 0), ent("a1", -100, 0), ent("a2", 100, 0),
    ent("c", 0, 0)];

  const { at, before, after } =
    untangle(discs, [link("b", "a1"), link("b", "a2")]);

  assert.equal(after, before);
  for (const d of discs) assert.deepEqual({ ...at[d.id] }, { x: d.x, y: d.y });
});

// --- layout: the stages together ---

// A force stage that puts every node at a spot set by hand, so the stages
// after it run with no randomness in them.
const placedAt = (spots) => (nodes) =>
  Object.fromEntries(nodes.map((n) => [n.id, { ...spots[n.id] }]));

// Four entities placed by hand so that the link a to b crosses the link c
// to d, and two sessions: one reached a and c, the other reached nothing.
// c and d are large and sit one above the other, just clear of each other,
// so the picture is taller than wide and only the fill makes it wide. A
// canvas this wide squeezes it hard from top to bottom: c's and d's rings
// come to overlap, and only untangle, run after the fill, parts them again.
// Both sessions start on the crossing, so only their placing moves them off
// the links and each other.
const values = (entity, k) =>
  Array.from({ length: k }, (_, i) => `${entity}:v${i}`);
const hand = {
  rings: [{ id: "a", values: values("a", 4) },
    { id: "b", values: values("b", 4) },
    { id: "c", values: values("c", 40) },
    { id: "d", values: values("d", 40) }],
  links: [{ source: "a", target: "b" }, { source: "c", target: "d" }],
  sessions: [
    { id: "s1", reach: [{ entity: "a", how: "made" },
      { entity: "c", how: "mentioned" }] },
    { id: "s0", reach: [] },
  ],
};
const handSpots = { a: { x: -130, y: 0 }, b: { x: 130, y: 0 },
  c: { x: 0, y: -120 }, d: { x: 0, y: 120 },
  s1: { x: 0, y: 0 }, s0: { x: 0, y: 0 } };
const layOutByHand = (picture = hand) => layout(picture,
  { w: 3000, h: 600 }, { force: placedAt(handSpots) });

// Each entity's ring: its centre and the radius its values sit at.
const ringsOf = (at) => hand.rings.map((e) => ({ e, c: at[e.id],
  r: Math.max(...e.values.map((v) => far(at[v], at[e.id]))) }));

test("the layout untangles after it fills: no links cross, no rings overlap",
  () => {
    const { at, faults } = layOutByHand();

    assert.ok(faults.before > 0);
    assert.equal(faults.after, 0);
    assert.ok(!segmentsCross(at.a, at.b, at.c, at.d));
    const rings = ringsOf(at);
    for (const p of rings) {
      for (const q of rings) {
        if (p !== q) assert.ok(far(p.c, q.c) >= p.r + q.r);
      }
    }
  });

test("each value sits on its entity's ring, clear of its links", () => {
  const { at } = layOutByHand();
  const partners = (id) => hand.links.flatMap((l) =>
    l.source === id ? [l.target] : l.target === id ? [l.source] : []);

  for (const { e, c, r } of ringsOf(at)) {
    for (const v of e.values) {
      // Rounding in the positions costs a hair of the radius and clearance.
      assert.ok(Math.abs(far(at[v], c) - r) < 1e-6);
      const angle = Math.atan2(at[v].y - c.y, at[v].x - c.x);
      for (const other of partners(e.id)) {
        const line = Math.atan2(at[other].y - c.y, at[other].x - c.x);
        assert.ok(arc(r, angle, line) >= LINK_CLEAR - 1e-6);
      }
    }
  }
});

test("a dated picture's session box is the larger, to hold the date", () => {
  assert.equal(sessionBox(hand), SESSION_BOX);
  assert.equal(sessionBox({ ...hand, dated: true }), DATED_BOX);
  assert.ok(DATED_BOX.w > SESSION_BOX.w && DATED_BOX.h > SESSION_BOX.h);
});

for (const dated of [false, true]) {
  test(`no session box covers a ring, a link or another box${dated ?
    ", dated" : ""}`, () => {
    const picture = { ...hand, dated };
    const box = sessionBox(picture);
    const { at } = layOutByHand(picture);
    // A box reaches this far from its centre at its corners.
    const reach = Math.hypot(box.w, box.h) / 2;

    for (const s of hand.sessions) {
      const p = at[s.id];
      for (const { c, r } of ringsOf(at)) assert.ok(far(p, c) >= r + reach);
      for (const l of hand.links) {
        assert.ok(toSegment(p, at[l.source], at[l.target]) >= reach);
      }
      for (const o of hand.sessions) {
        if (o === s) continue;
        const q = at[o.id];
        assert.ok(Math.abs(p.x - q.x) >= box.w ||
          Math.abs(p.y - q.y) >= box.h);
      }
    }
  });
}

test("the entities take the shape of a wide canvas", () => {
  const { at } = layOutByHand();
  const span = (k) => Math.max(...hand.rings.map((e) => at[e.id][k])) -
    Math.min(...hand.rings.map((e) => at[e.id][k]));

  assert.ok(span("x") > span("y"));
});

test("a session pulls an entity it only re-said more weakly", () => {
  // Two unlinked entities far apart: fill leaves fewer than three where they
  // are, and untangle has nothing to undo, so the pulls alone place it.
  const picture = { rings: [{ id: "a", values: [] }, { id: "b", values: [] }],
    links: [], sessions: [{ id: "s", reach: [
      { entity: "a", how: "mentioned" }, { entity: "b", how: "made" }] }] };
  const spots = { a: { x: 0, y: 0 }, b: { x: 400, y: 0 }, s: { x: 200, y: 0 } };

  const { at } = layout(picture, CANVAS, { force: placedAt(spots) });

  assert.ok(far(at.s, at.b) < far(at.s, at.a));
});

// --- layout: with fCoSE ---

test("the layout places every node the picture draws, and nothing else", () => {
  // Two sessions: the first makes a and b, linked, the second makes c and
  // re-says a's value. The one test of fCoSE itself: only the keys are
  // checked, so its randomness doesn't matter.
  const D = {
    sessions: [{ index: 1, tier_name: "short" }, { index: 2, tier_name: "long" }],
    entity_types: [{ name: "person", relations: ["name"] }],
    entities: [{ id: "a", type: "person", session: 1 },
      { id: "b", type: "person", session: 1 },
      { id: "c", type: "person", session: 2 }],
    values: [
      { id: "a1", entity: "a", relation: "name", session: 1, said_in: [2] },
      { id: "c1", entity: "c", relation: "name", session: 2, said_in: [] },
    ],
    links: [{ source: "a", target: "b", relation: "knows", session: 1 }],
  };
  const picture = GraphPicture.of(D);
  const nodes = picture.elements.filter((e) => e.group === "nodes")
    .map((e) => e.data.id);

  const { at } = layout(picture, CANVAS);

  assert.deepEqual(Object.keys(at).sort(), nodes.sort());
});

// The rendered rectangle a model box takes under a viewport.
const rendered = (box, { zoom, pan }) => ({ x1: box.x1 * zoom + pan.x,
  y1: box.y1 * zoom + pan.y, x2: box.x2 * zoom + pan.x,
  y2: box.y2 * zoom + pan.y });
const FIT_LIMITS = { pad: 30, minZoom: 0.03, maxZoom: 8 };

test("a fit centres the graph in the area left free, padded on its tight side", () => {
  const box = { x1: -100, y1: -50, x2: 300, y2: 250 };
  const area = { x: 280, y: 0, w: 1000, h: 600 };

  const r = rendered(box, fitInto(box, area, FIT_LIMITS));

  assert.ok(Math.abs(r.y1 - 30) < 1e-9 && Math.abs(r.y2 - 570) < 1e-9);
  assert.ok(Math.abs((r.x1 + r.x2) / 2 - 780) < 1e-9);
  assert.ok(r.x1 >= 280 + 30);
});

test("a fit keeps within the zoom limits, still centred", () => {
  const box = { x1: 0, y1: 0, x2: 2, y2: 1 };
  const area = { x: 0, y: 0, w: 800, h: 600 };

  const view = fitInto(box, area, FIT_LIMITS);
  const r = rendered(box, view);

  assert.equal(view.zoom, 8);
  assert.deepEqual([(r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2], [400, 300]);
});
