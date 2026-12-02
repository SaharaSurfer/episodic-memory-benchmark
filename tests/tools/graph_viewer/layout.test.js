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
  placeMarks, LINK_CLEAR, THROUGH_SLACK, OVERLAP_SLACK, OVERLAP_COST, fitInto } = GraphLayout;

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

test("the layout places every node the picture draws, marks too, and " +
  "nothing else", () => {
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
    // As a challenge's: a is N and H, and c an injected lure with its value.
    roles: { a: { roles: ["named", "holder"], origin: "base" },
      c: { roles: ["lure"], origin: "delta" },
      c1: { roles: [], origin: "delta" } },
  };
  const picture = GraphPicture.of(D);
  const nodes = picture.elements.filter((e) => e.group === "nodes")
    .map((e) => e.data.id);

  const { at } = layout(picture, CANVAS);

  assert.deepEqual(Object.keys(at).sort(), nodes.sort());
});

// --- placeMarks ---

// Entity and value widths, and the badge a single letter makes.
const ENTITY = 22, VALUE = 7;
const BADGE = { w: GraphPicture.badgeWidth(1), h: 11 };
// How far from a node's centre the near side of the badge nearest it
// sits: the node's reach and the badge's gap beyond its drawn edge.
const clearOf = (size) => size / 2 + GraphLayout.NODE_CLEAR +
  GraphLayout.BADGE_GAP;

// A hand-placed scene for placeMarks: each entity's centre and its values'
// angles and distance, the links, the badges as [node id, strong, letters],
// and the nodes with a dot. A value's id is its entity's and its index.
function scene({ entities, links = [], badges, dots = [], sessions = [],
  dated = false }) {
  const at = {}, sizes = {}, rings = [];
  for (const [id, { x, y, angles = [], r = 40 }] of Object.entries(entities)) {
    at[id] = { x, y };
    sizes[id] = ENTITY;
    const values = angles.map((a, i) => {
      const v = id + i;
      at[v] = { x: x + r * Math.cos(a), y: y + r * Math.sin(a) };
      sizes[v] = VALUE;
      return v;
    });
    rings.push({ id, values });
  }
  for (const s of sessions) at[s.id] = s.at;
  const picture = { rings, links, sizes, dated,
    sessions: sessions.map((s) => ({ id: s.id, reach: [] })),
    marks: { badges: badges.map(([of, strong = false, letters = 1]) => ({
      id: "bdg:" + of, of, w: GraphPicture.badgeWidth(letters), h: BADGE.h,
      strong })), dots: dots.map((of) => ({ id: "dot:" + of, of })) } };
  return { at, sizes, picture, placed: placeMarks(picture, at) };
}

const deg = (d) => d * Math.PI / 180;
// Every 15 degrees round, but for these.
const everyFifteen = (but = []) => Array.from({ length: 24 }, (_, i) => i * 15)
  .filter((d) => !but.includes(d)).map(deg);
// A badge's box from its centre.
const boxAt = (c, { w, h } = BADGE) => ({ x0: c.x - w / 2, x1: c.x + w / 2,
  y0: c.y - h / 2, y1: c.y + h / 2 });
// How far out from p the box's near side lies, in the direction of the
// box's centre: the distance to the nearest line square to that direction
// that touches the box.
function nearEdge(p, c, { w, h } = BADGE) {
  const d = Math.hypot(c.x - p.x, c.y - p.y);
  const ux = (c.x - p.x) / d, uy = (c.y - p.y) / d;
  return d - Math.abs(ux) * w / 2 - Math.abs(uy) * h / 2;
}
// Whether the box covers any point of the segment a to b, by stepping
// along it finely.
function boxCrosses(box, a, b) {
  for (let i = 0; i <= 1000; i++) {
    const x = a.x + (b.x - a.x) * i / 1000, y = a.y + (b.y - a.y) * i / 1000;
    if (x > box.x0 && x < box.x1 && y > box.y0 && y < box.y1) return true;
  }
  return false;
}
// Whether the box covers any of a disc.
const boxCoversDisc = (box, c, r) => Math.hypot(
  Math.max(box.x0, Math.min(c.x, box.x1)) - c.x,
  Math.max(box.y0, Math.min(c.y, box.y1)) - c.y) < r;
// Each node's disc the box covers, by id.
const coveredBy = ({ at, sizes }, box) => Object.keys(sizes)
  .filter((id) => boxCoversDisc(box, at[id], sizes[id] / 2));
const close = (a, b) => Math.abs(a - b) < 1e-9;
// The script's objects fail a strict compare with ours, so each is copied
// into this realm first.
const plain = (x) => JSON.parse(JSON.stringify(x));

test("a dot sits at its node's centre", () => {
  const s = scene({ entities: { e: { x: 5, y: 7, angles: [0] } },
    badges: [], dots: ["e", "e0"] });

  assert.deepEqual(plain(s.placed), { "dot:e": { x: 5, y: 7 },
    "dot:e0": plain(s.at.e0) });
});

test("a value's badge goes outward along its spoke", () => {
  const s = scene({ entities: { e: { x: 0, y: 0, angles: [0] } },
    badges: [["e0"]] });
  const c = s.placed["bdg:e0"];

  assert.ok(close(c.y, 0));
  assert.ok(close(nearEdge(s.at.e0, c), clearOf(VALUE)), c.x);
});

test("a two-letter badge keeps the same gap from its value, its width " +
  "along the axis it is wide on", () => {
  // A slanting spoke, where a box wider than it is tall reaches further
  // along x than along y.
  const s = scene({ entities: { e: { x: 0, y: 0, angles: [deg(30)] } },
    badges: [["e0", true, 2]] });
  const size = { w: GraphPicture.badgeWidth(2), h: BADGE.h };
  const c = s.placed["bdg:e0"];

  assert.ok(close(nearEdge(s.at.e0, c, size), clearOf(VALUE)),
    nearEdge(s.at.e0, c, size));
  assert.ok(close(Math.atan2(c.y - s.at.e0.y, c.x - s.at.e0.x), deg(30)));
});

test("a value's badge fans off its spoke, at most 60 degrees, when the " +
  "way out is taken", () => {
  // Another entity just beyond the value, on its spoke.
  const s = scene({ entities: { e: { x: 0, y: 0, angles: [0] },
    f: { x: 62, y: 0 } }, badges: [["e0"]] });
  const c = s.placed["bdg:e0"];
  const turn = Math.abs(Math.atan2(c.y - s.at.e0.y, c.x - s.at.e0.x));

  assert.ok(turn > 0 && turn <= deg(60) + 1e-9, turn);
  assert.deepEqual(coveredBy(s, boxAt(c)), []);
});

test("an entity's badge takes a clear spot touching it, between its spokes",
  () => {
    const s = scene({ entities: { e: { x: 0, y: 0,
      angles: [0, 90, 180, 270].map(deg) } }, badges: [["e"]] });
    const c = s.placed["bdg:e"];
    const box = boxAt(c);

    assert.ok(nearEdge(s.at.e, c) <= clearOf(ENTITY) + GraphLayout.BADGE_TOUCH);
    assert.deepEqual(coveredBy(s, box), []);
    for (const v of s.picture.rings[0].values) {
      assert.ok(!boxCrosses(box, s.at.e, s.at[v]), v);
    }
    // Of four like gaps, the upper right's.
    assert.ok(c.x > 0 && c.y < 0);
  });

// An entity whose spokes, 15 degrees apart, leave no gap a badge fits in
// touching it, and from it a link to each of these entities, far off.
const crowded = ({ but = [], to = {}, from = {}, dots = [] }) => scene({
  entities: { e: { x: 0, y: 0, angles: everyFifteen(but) },
    ...to, ...from },
  links: Object.keys(to).map((t) => ({ source: "e", target: t }))
    .concat(Object.keys(from).map((f) => ({ source: f, target: "e" }))),
  badges: [["e"]], dots });

test("with no gap clear, an entity's badge lies over its link, as near " +
  "as it covers nothing but thin spokes", () => {
  const s = crowded({ but: [0], to: { f: { x: 300, y: 0 } } });
  const c = s.placed["bdg:e"];
  const box = boxAt(c);

  assert.ok(close(c.y, 0));
  assert.ok(close(nearEdge(s.at.e, c), clearOf(ENTITY)));
  assert.deepEqual(coveredBy(s, box), []);
  // The spokes either side of the link run under it.
  assert.ok(s.picture.rings[0].values.some((v) =>
    boxCrosses(box, s.at.e, s.at[v])));
});

test("a badge over a link that ends at its entity stays past the arrowhead",
  () => {
    const s = crowded({ but: [0], from: { f: { x: 300, y: 0 } } });
    const c = s.placed["bdg:e"];

    assert.ok(close(c.y, 0));
    assert.ok(nearEdge(s.at.e, c) >= clearOf(ENTITY) + GraphLayout.ARROW_CLEAR);
  });

test("of two links, the badge takes the one with the widest room", () => {
  // The link to the left has 30 degrees to each neighbouring spoke, the one
  // to the right 15.
  const s = crowded({ but: [0, 165, 180, 195],
    to: { f: { x: 300, y: 0 }, g: { x: -300, y: 0 } } });
  const c = s.placed["bdg:e"];

  assert.ok(close(c.y, 0) && c.x < 0, c.x);
});

test("with no gap and no link, an entity's badge goes inside it", () => {
  assert.deepEqual(plain(crowded({}).placed["bdg:e"]), { x: 0, y: 0 });
});

test("inside an entity with a dot, its badge takes the spot covering " +
  "least, never beyond the ring of values", () => {
  const s = crowded({ dots: ["e"] });
  const c = s.placed["bdg:e"];
  const ringEdge = 40 + VALUE / 2;

  // Between two spokes, over neither value nor the entity and its dot.
  assert.deepEqual(coveredBy(s, boxAt(c)), []);
  assert.ok(nearEdge(s.at.e, c) <= ringEdge, nearEdge(s.at.e, c));
});

test("an entity with no values keeps its badge near, if inside it can't go",
  () => {
    // Its dot inside, and a dated session's box over every spot touching it.
    const s = scene({ entities: { e: { x: 0, y: 0 } }, badges: [["e"]],
      dots: ["e"], sessions: [{ id: "s", at: { x: 0, y: 0 } }], dated: true });

    assert.ok(nearEdge(s.at.e, s.placed["bdg:e"]) <=
      clearOf(ENTITY) + GraphLayout.ARROW_CLEAR + 1e-9);
  });

test("a badge on a link stays inside the ring of values, going inside its " +
  "entity rather than out past it", () => {
  // A tight ring: along the link, past the arrowhead, the spokes' values
  // leave room only beyond the ring.
  const s = scene({ entities: { e: { x: 0, y: 0, r: 20,
    angles: everyFifteen([0]) }, f: { x: 300, y: 0 } },
    links: [{ source: "f", target: "e" }], badges: [["e"]] });

  assert.deepEqual(plain(s.placed["bdg:e"]), { x: 0, y: 0 });
});

test("two badges side by side don't overlap, N's placed first", () => {
  const s = scene({ entities: { e: { x: 0, y: 0, r: 30,
    angles: [0, 15].map(deg) } }, badges: [["e1"], ["e0", true]] });
  const a = boxAt(s.placed["bdg:e0"]), b = boxAt(s.placed["bdg:e1"]);
  const overlap = a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1;

  assert.ok(!overlap);
  // The strong one kept its spoke.
  assert.ok(close(s.placed["bdg:e0"].y, 0));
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
