"use strict";

// The graph viewer's layout, as functions of plain data that return
// positions: the page hands in the picture and the canvas's size and applies
// what comes back. Of the picture it reads only `rings`, `links`, `sessions`
// and `dated`, and `sizes` and `marks` for a challenge's marks, so any object
// with those will do.
const GraphLayout = (() => {
  const RING_GAP = 14;     // px between neighbouring values on a ring
  const RING_MARGIN = 12;  // px of an entity's disc beyond its ring
  const LINK_CLEAR = 9;    // px a value keeps from a link's line
  // Ring slots a link's clearance costs, so fCoSE sizes the disc it gets.
  const SLOTS_PER_LINK = 1.3;
  // How hard a session pulls the entities it reached together. Tried 0 (off),
  // 0.01, 0.03 and 0.08: stronger puts sessions nearer their entities and
  // leaves more tangles to undo; 0.03 is the balance chosen between them.
  const SESSION_PULL = 0.03;
  const PULL_LENGTH = 120;  // px a session's pull would rest at
  const SESSION_BOX = { w: 30, h: 16 };  // px of a session's drawn box
  // A dated session's box holds its date under its label: two lines of the
  // 8 px label, as wide as the date's ten characters.
  const DATED_BOX = { w: 52, h: 26 };
  // The box every session of the picture is drawn as.
  const sessionBox = (picture) => (picture.dated ? DATED_BOX : SESSION_BOX);
  const SESSION_ROOM = 4;   // px a session takes beyond its drawn box
  const GRID_MARGIN = 120;  // px the grid of spots reaches past the entities
  const SESSION_STEP = 16;  // px between the grid spots a session may take
  const SESSION_PAD = 8;    // px a session box keeps from what it must clear
  // How hard a session pulls, in placing it, an entity it created or gave a
  // value to, and one whose values it only re-said.
  const CREATE_PULL = 1;
  const MENTION_PULL = 0.3;
  // The proportions, width over height, assumed for a canvas not yet sized.
  const USUAL_ASPECT = 1.6;
  // The share, in powers, of a reshaping that goes into stretching one axis;
  // the rest squeezes the other. Squeezing crowds the discs, so most of it.
  const STRETCH_SHARE = 0.75;
  // Untangle's search: how many passes at most, how many spots it tries on
  // each circle around a neighbour, and how far beyond touching each circle
  // lies, one snug and one roomier.
  const UNTANGLE_PASSES = 6;
  const SPOTS_PER_CIRCLE = 24;
  const SPOT_GAPS = [24, 90];
  // px of a disc a link may graze, and two discs may share, before either
  // counts as a fault. An overlap costs more than a crossing, as it hides
  // values; three crossings are worth parting two discs.
  const THROUGH_SLACK = 6;
  const OVERLAP_SLACK = 8;
  const OVERLAP_COST = 3;
  // How hard a session pulls an entity, by how it reached it.
  const PULL = { made: CREATE_PULL, mentioned: MENTION_PULL };
  // The px every node is taken to reach beyond its drawn edge, and the px
  // further out a badge keeps from its own node.
  const NODE_CLEAR = 1;
  const BADGE_GAP = 1;
  // The px a badge's box is grown by in what it covers: half a line's
  // stroke, so a badge never rests on a line's edge.
  const STROKE_PAD = 0.5;
  // How far out a badge in a gap may sit and still touch its node.
  const BADGE_TOUCH = 3;
  // The px a badge on a link keeps from its node where the link ends there,
  // clear of the arrowhead; how much further out it may look along the link,
  // and in what steps. An entity with no values may hold its badge as far
  // out as past the arrowhead, and no further.
  const ARROW_CLEAR = 6;
  const LINK_REACH = 6;
  const LINK_STEP = 1.5;
  // The px a badge's near edge keeps inside the outer edge of its entity's
  // ring of values.
  const RING_INSET = 2;
  // A value's badge fans out from its spoke in these steps, at most three a
  // side, and steps out from the value by these px if every angle is taken.
  const FAN_STEP = Math.PI / 9;
  const FAN_TURNS = [0, 1, -1, 2, -2, 3, -3];
  const FAN_OUT = [0, 4, 9];
  // What a spot costs for each thing it covers: a node or a session's box,
  // a badge placed before it, a line. A badge hides more than a node does,
  // and a thin line less than either, so a value's badge may lie over one
  // rather than step out.
  const COVER_NODE = 10;
  const COVER_BADGE = 12;
  const COVER_LINE = 3;
  // What a value's badge pays per fan step off its spoke, and per px out:
  // far less than covering anything, so they only break ties.
  const FAN_TURN_COST = 0.4;
  const FAN_OUT_COST = 0.5;
  // What an entity's badge in a gap pays per px out from its node and per
  // radian off the upper right, and earns per radian of the gap's width:
  // near, upper right and roomy, in that order of weight.
  const GAP_OUT_COST = 0.15;
  const GAP_TURN_COST = 0.3;
  const GAP_ROOM_GAIN = 0.2;
  // Angles closer than this are the same angle.
  const SAME_ANGLE = 1e-6;
  // Where a badge sits when nothing else tells: the upper right.
  const UPPER_RIGHT = -Math.PI / 4;

  // Each session with the weight of its pull on each entity it reached.
  // sessions: [{ id, reach: [{ entity, how }] }]
  // → [{ id, touched: [{ entity, w }] }]
  const weigh = (sessions) => sessions.map((s) => ({ id: s.id,
    touched: s.reach.map((r) => ({ entity: r.entity, w: PULL[r.how] })) }));

  // The smallest ring that seats k values RING_GAP apart.
  const ringRadius = (k) => Math.max(26, k * RING_GAP / (2 * Math.PI));

  // Spread the entities and sessions, each a disc of its own diameter, with
  // fCoSE: the one place the library is reached, and the layout's default
  // force stage. A link is a short, stiff spring, so linked entities end up
  // next to each other; a session's pull is a long, weak one, so the
  // entities it reached drift together.
  // nodes: [{ id, size }], links and pulls: [{ source, target }]
  // → { id: { x, y } }
  function force(nodes, links, pulls) {
    const edge = (kind) => (l, i) => ({ group: "edges", data: { kind,
      id: kind + i, source: l.source, target: l.target } });
    const sim = cytoscape({ headless: true, styleEnabled: true,
      style: [{ selector: "node", style: { width: "data(w)",
        height: "data(w)" } }],
      elements: nodes.map((n) => ({ group: "nodes",
        data: { id: n.id, w: n.size } }))
        .concat(links.map(edge("link")), pulls.map(edge("pull"))) });
    const isLink = (e) => e.data("kind") === "link";
    sim.layout({ name: "fcose", animate: false, fit: false, randomize: true,
      quality: "proof", nodeDimensionsIncludeLabels: false,
      nodeSeparation: 60, gravity: 0.25, numIter: 2500, packComponents: true,
      nodeRepulsion: 16000,
      idealEdgeLength: (e) => isLink(e) ? 30 : PULL_LENGTH,
      edgeElasticity: (e) => isLink(e) ? 0.45 : SESSION_PULL }).run();

    const at = {};
    sim.nodes().forEach((n) => {
      at[n.id()] = { x: n.position("x"), y: n.position("y") };
    });
    sim.destroy();
    return at;
  }

  // k angles on a ring, none within LINK_CLEAR of a link's line, so no value
  // sits on a line its own entity draws. The ring grows until that many fit.
  // → { r, angles: [k angles] }
  function ringSlots(k, linkAngles) {
    for (let r = ringRadius(k); ; r += 4) {
      const n = Math.floor(2 * Math.PI * r / RING_GAP), free = [];
      for (let i = 0; i < n; i++) {
        const a = i / n * 2 * Math.PI;
        const clear = linkAngles.every((l) => {
          const d = Math.abs(a - l) % (2 * Math.PI);
          return Math.min(d, 2 * Math.PI - d) * r >= LINK_CLEAR;
        });
        if (clear) free.push(a);
      }
      if (free.length >= k) {
        return { r, angles: Array.from({ length: k },
          (_, i) => free[Math.floor(i * free.length / k)]) };
      }
    }
  }

  // The values around their entity's centre, in the order given, so the
  // versions of one pair sit next to each other, clear of the entity's links.
  // → { r, at: { id: { x, y } } }
  function ring(centre, values, linkAngles) {
    const { r, angles } = ringSlots(values.length, linkAngles), at = {};
    values.forEach((id, i) => {
      at[id] = { x: centre.x + r * Math.cos(angles[i]),
        y: centre.y + r * Math.sin(angles[i]) };
    });
    return { r, at };
  }

  // Shape the picture to the canvas. Turning and stretching the whole plane
  // keeps a crossing-free picture crossing-free, so: turn it until its long
  // axis lies along the canvas's long side, then stretch one axis and
  // squeeze the other (less) until the box around the discs has the
  // canvas's proportions. Fewer than three discs have no shape worth fitting.
  // discs: [{ id, x, y, r }], canvas: { w, h } → { id: { x, y } }
  function fillFrame(discs, canvas) {
    if (discs.length < 3) {
      return Object.fromEntries(discs.map((d) => [d.id, { x: d.x, y: d.y }]));
    }
    const target = canvas.w && canvas.h ? canvas.w / canvas.h : USUAL_ASPECT;

    const mx = discs.reduce((a, d) => a + d.x, 0) / discs.length;
    const my = discs.reduce((a, d) => a + d.y, 0) / discs.length;
    let sxx = 0, syy = 0, sxy = 0;
    for (const d of discs) {
      sxx += (d.x - mx) ** 2; syy += (d.y - my) ** 2;
      sxy += (d.x - mx) * (d.y - my);
    }

    // The angle of the long axis; turn it flat, or upright for a tall canvas.
    const turn = -Math.atan2(2 * sxy, sxx - syy) / 2 +
      (target < 1 ? Math.PI / 2 : 0);
    const cos = Math.cos(turn), sin = Math.sin(turn);
    const turned = discs.map((d) => {
      const x = d.x - mx, y = d.y - my;
      return { x: x * cos - y * sin, y: x * sin + y * cos, r: d.r };
    });

    const span = (k) => Math.max(...turned.map((p) => p[k] + p.r)) -
      Math.min(...turned.map((p) => p[k] - p.r));
    const ratio = target / (span("x") / span("y"));
    const kx = ratio ** (ratio > 1 ? STRETCH_SHARE : 1 - STRETCH_SHARE);
    const ky = kx / ratio;
    return Object.fromEntries(discs.map((d, i) =>
      [d.id, { x: turned[i].x * kx, y: turned[i].y * ky }]));
  }

  // The distance from a point to the segment a to b.
  function toSegment(x, y, a, b) {
    const dx = b.x - a.x, dy = b.y - a.y, len = dx * dx + dy * dy;
    const t = Math.max(0, Math.min(1,
      len ? ((x - a.x) * dx + (y - a.y) * dy) / len : 0));
    return Math.hypot(x - a.x - t * dx, y - a.y - t * dy);
  }

  // fCoSE minimises spring energy, not crossings, and leaves some that
  // moving one entity would undo. This is a local search on its result. A
  // fault is a link crossing a link, a link running through another
  // entity's disc, or two discs overlapping. Each entity in a fault, with
  // the leaf entities hanging off it, tries spots around each of its
  // neighbours and takes the one with the fewest faults, if that is fewer
  // than now. The link graph of a backbone is nearly a forest, which is why
  // so simple a search clears it; nothing guarantees it on a denser one.
  // discs: [{ id, x, y, r }], links: [{ source, target }]
  // → { at: { id: { x, y } }, before: faults found, after: faults left }
  function untangle(discs, links) {
    const N = discs.map((d) => ({ x: d.x, y: d.y, r: d.r, adj: [] }));
    const index = new Map(discs.map((d, i) => [d.id, i]));
    const L = links.map((l) => [index.get(l.source), index.get(l.target)]);
    L.forEach(([a, b]) => { N[a].adj.push(b); N[b].adj.push(a); });

    const side = (p, q, r) => Math.sign((q.x - p.x) * (r.y - p.y) -
      (q.y - p.y) * (r.x - p.x));
    // Links that share an entity meet there, which is no crossing.
    const cross = ([a, b], [c, d]) => a !== c && a !== d && b !== c &&
      b !== d && side(N[a], N[b], N[c]) * side(N[a], N[b], N[d]) < 0 &&
      side(N[c], N[d], N[a]) * side(N[c], N[d], N[b]) < 0;
    const through = ([a, b], k) => k !== a && k !== b &&
      toSegment(N[k].x, N[k].y, N[a], N[b]) < N[k].r - THROUGH_SLACK;
    const overlap = (i, k) => i !== k && Math.hypot(N[i].x - N[k].x,
      N[i].y - N[k].y) < N[i].r + N[k].r - OVERLAP_SLACK;

    // The faults that involve a group of entities, each counted once; `hit`,
    // if given, collects every entity in one.
    const faults = (group, hit) => {
      const mark = (...ids) => { if (hit) ids.forEach((i) => hit.add(i)); };
      const mine = new Set(group);
      let f = 0;
      L.forEach((m, mi) => {
        const own = mine.has(m[0]) || mine.has(m[1]);
        L.forEach((l, li) => {
          if (!own || (li < mi && (mine.has(l[0]) || mine.has(l[1])))) return;
          if (li !== mi && cross(m, l)) { f++; mark(...m, ...l); }
        });
        N.forEach((_, k) => {
          if ((own || mine.has(k)) && through(m, k)) { f++; mark(...m, k); }
        });
      });

      for (const i of group) {
        N.forEach((_, k) => {
          if ((!mine.has(k) || k > i) && overlap(i, k)) {
            f += OVERLAP_COST; mark(i, k);
          }
        });
      }

      return f;
    };

    const all = N.map((_, i) => i);
    const before = faults(all);
    for (let pass = 0; pass < UNTANGLE_PASSES; pass++) {
      const hit = new Set();
      if (!faults(all, hit)) break;
      let moved = false;
      // Leaves first: moving one disturbs nothing else.
      const order = [...hit].sort((a, b) => N[a].adj.length - N[b].adj.length);
      for (const i of order) {
        const leaves = N[i].adj.length > 1
          ? N[i].adj.filter((k) => N[k].adj.length === 1) : [];
        const group = [i, ...leaves];
        const home = group.map((k) => ({ x: N[k].x, y: N[k].y }));
        const shift = (x, y) => group.forEach((k, g) => {
          N[k].x = home[g].x + x - home[0].x;
          N[k].y = home[g].y + y - home[0].y;
        });
        let best = null, least = faults(group);
        if (!least) continue;

        for (const k of N[i].adj.filter((k) => !leaves.includes(k))) {
          for (const gap of SPOT_GAPS) {
            for (let s = 0; s < SPOTS_PER_CIRCLE; s++) {
              const d = N[i].r + N[k].r + gap;
              const t = s / SPOTS_PER_CIRCLE * 2 * Math.PI;
              const x = N[k].x + d * Math.cos(t), y = N[k].y + d * Math.sin(t);
              shift(x, y);
              const f = faults(group);
              if (f < least) { least = f; best = { x, y }; }
            }
          }
        }
        shift(best ? best.x : home[0].x, best ? best.y : home[0].y);
        moved ||= !!best;
      }
      if (!moved) break;
    }

    return { at: Object.fromEntries(discs.map((d, i) =>
      [d.id, { x: N[i].x, y: N[i].y }])), before, after: faults(all) };
  }

  // The spots of a grid, SESSION_STEP apart over a box, that no obstacle
  // covers, column by column. An obstacle is tried only against the spots of
  // the box around it: trying every spot against every obstacle took about
  // half a second at 32 sessions.
  // box: { x0, x1, y0, y1 }, obstacles: [{ x0, x1, y0, y1, covers(x, y) }],
  // each with the box it covers nothing outside of → [{ x, y }]
  function freeSpots(box, obstacles) {
    const xs = [], ys = [];
    for (let x = box.x0; x <= box.x1; x += SESSION_STEP) xs.push(x);
    for (let y = box.y0; y <= box.y1; y += SESSION_STEP) ys.push(y);

    // The grid lines an interval reaches, and one more on each side: a line
    // is a sum of steps, so it may lie a rounding off where division puts it.
    const lines = (from, to, origin, count) => [
      Math.max(0, Math.floor((from - origin) / SESSION_STEP) - 1),
      Math.min(count - 1, Math.ceil((to - origin) / SESSION_STEP) + 1)];
    const covered = new Uint8Array(xs.length * ys.length);
    for (const o of obstacles) {
      const [i0, i1] = lines(o.x0, o.x1, box.x0, xs.length);
      const [j0, j1] = lines(o.y0, o.y1, box.y0, ys.length);
      for (let i = i0; i <= i1; i++) {
        for (let j = j0; j <= j1; j++) {
          if (o.covers(xs[i], ys[j])) covered[i * ys.length + j] = 1;
        }
      }
    }

    const spots = [];
    xs.forEach((x, i) => ys.forEach((y, j) => {
      if (!covered[i * ys.length + j]) spots.push({ x, y });
    }));
    return spots;
  }

  // Each session goes to the grid spot with the least total distance to the
  // entities it reached, weighted, among spots clear of every ring, link line
  // and session already placed. Busiest first, so the sessions that reached
  // most get the spots nearest their entities. A session that reached
  // nothing goes to the grid's corner; one with no free spot left keeps the
  // place physics gave it.
  // sessions: [{ id, touched: [{ entity, w }] }], at: { id: { x, y } },
  // discs: [{ x, y, r }], segs: [[{ x, y }, { x, y }]], box: { w, h }
  // → { id: { x, y } }
  function placeSessions(sessions, at, discs, segs, box = SESSION_BOX) {
    const W = box.w + SESSION_ROOM, H = box.h + SESSION_ROOM;
    const PAD = SESSION_PAD;
    const xs = discs.map((d) => d.x), ys = discs.map((d) => d.y);
    const x0 = Math.min(...xs) - GRID_MARGIN;
    const x1 = Math.max(...xs) + GRID_MARGIN;
    const y0 = Math.min(...ys) - GRID_MARGIN;
    const y1 = Math.max(...ys) + GRID_MARGIN;
    const spots = freeSpots({ x0, x1, y0, y1 }, discs.map((d) => {
      const reach = d.r + W / 2 + PAD;
      return { x0: d.x - reach, x1: d.x + reach, y0: d.y - reach,
        y1: d.y + reach,
        covers: (x, y) => Math.hypot(d.x - x, d.y - y) < reach };
    }).concat(segs.map(([a, b]) => {
      const reach = H / 2 + PAD;
      return { x0: Math.min(a.x, b.x) - reach, x1: Math.max(a.x, b.x) + reach,
        y0: Math.min(a.y, b.y) - reach, y1: Math.max(a.y, b.y) + reach,
        covers: (x, y) => toSegment(x, y, a, b) < reach };
    })));

    const placed = [], out = {};
    const order = [...sessions].sort((a, b) =>
      b.touched.length - a.touched.length);
    for (const s of order) {
      let best = null, bestCost = Infinity;
      const pulls = s.touched.map((t) => ({ w: t.w, x: at[t.entity].x,
        y: at[t.entity].y }));
      for (const p of spots) {
        let cost = pulls.length ? 0 : Math.hypot(p.x - x0, p.y - y0);
        // The sum only grows, so a spot is dropped once it has lost.
        for (const t of pulls) {
          cost += t.w * Math.hypot(t.x - p.x, t.y - p.y);
          if (cost >= bestCost) break;
        }
        if (cost >= bestCost) continue;
        if (placed.some((q) => Math.abs(q.x - p.x) < W + PAD &&
            Math.abs(q.y - p.y) < H + PAD)) continue;
        bestCost = cost;
        best = p;
      }
      if (best) placed.push(best);
      out[s.id] = best || at[s.id];
    }
    return out;
  }

  // Physics places the entities; each entity's values go on a ring around
  // it. With the values in the simulation too, the layout took about ten
  // seconds at 32 sessions and links cut through other entities' values, so
  // fCoSE spreads the entities and their links alone, each entity as large
  // as the disc its ring will occupy, and the rings are placed afterwards.
  // A link takes room on the ring, so each one makes the disc larger.
  // Sessions join the simulation, pulling on the entities they reached, and
  // are moved after the rings to free spots near those entities; a
  // challenge's marks go last, over the nodes they mark. Before the rings go
  // on, the entities are shaped to the canvas's proportions, then untangled;
  // the sessions are not, as they are placed afresh. The force stage can be
  // swapped for another of force's shape, so a test can place by hand.
  // picture: { rings: [{ id, values: [value id in chain order] }],
  //   links: [{ source, target }],
  //   sessions: [{ id, reach: [{ entity, how: "made" | "mentioned" }] }],
  //   dated: whether the sessions are drawn with their dates,
  //   sizes, marks: a challenge's, as placeMarks reads them, if any },
  // canvas: { w, h }, options: { force }
  // → { at: { id: { x, y } } for every entity, value, session and mark,
  //   faults: { before, after } untangle }
  function layout(picture, canvas, { force: spread = force } = {}) {
    const { rings: entities, links } = picture;
    const box = sessionBox(picture);
    const sessions = weigh(picture.sessions);
    const linksOf = Object.fromEntries(entities.map((e) => [e.id, []]));
    for (const l of links) {
      linksOf[l.source].push(l.target);
      linksOf[l.target].push(l.source);
    }
    const pulls = sessions.flatMap((s) =>
      s.touched.map((t) => ({ source: s.id, target: t.entity })));
    const sizes = Object.fromEntries(entities.map((e) => [e.id,
      2 * (ringRadius(e.values.length +
        SLOTS_PER_LINK * linksOf[e.id].length) + RING_MARGIN)]));
    const at = spread(entities.map((e) => ({ id: e.id, size: sizes[e.id] }))
      .concat(sessions.map((s) => ({ id: s.id,
        size: box.w + SESSION_ROOM }))), links, pulls);

    const discsOf = () => entities.map((e) => ({ id: e.id,
      x: at[e.id].x, y: at[e.id].y, r: sizes[e.id] / 2 }));
    Object.assign(at, fillFrame(discsOf(), canvas));
    const { at: untangled, before, after } = untangle(discsOf(), links);
    Object.assign(at, untangled);

    const discs = [];
    for (const e of entities) {
      const p = at[e.id];
      const linkAngles = linksOf[e.id].map((other) =>
        Math.atan2(at[other].y - p.y, at[other].x - p.x));
      const { r, at: onRing } = ring(p, e.values, linkAngles);
      Object.assign(at, onRing);
      discs.push({ x: p.x, y: p.y, r });
    }
    const segs = links.map((l) => [at[l.source], at[l.target]]);
    Object.assign(at, placeSessions(sessions, at, discs, segs, box));
    if (picture.marks) Object.assign(at, placeMarks(picture, at));
    return { at, faults: { before, after } };
  }

  // Whether the segment a to b crosses the box, by clipping it to the box's
  // four sides in turn.
  function segmentHitsBox(box, a, b) {
    let t0 = 0, t1 = 1;
    const dx = b.x - a.x, dy = b.y - a.y;
    for (const [p, q] of [[-dx, a.x - box.x0], [dx, box.x1 - a.x],
      [-dy, a.y - box.y0], [dy, box.y1 - a.y]]) {
      if (p === 0) {
        if (q < 0) return false;
        continue;
      }
      const t = q / p;
      if (p < 0) {
        if (t > t1) return false;
        t0 = Math.max(t0, t);
      } else {
        if (t < t0) return false;
        t1 = Math.min(t1, t);
      }
    }
    return true;
  }

  // Whether two boxes overlap, and whether a box and a disc do.
  const boxesHit = (a, b) => a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 &&
    b.y0 < a.y1;
  const discHitsBox = (box, d) => Math.hypot(
    Math.max(box.x0, Math.min(d.x, box.x1)) - d.x,
    Math.max(box.y0, Math.min(d.y, box.y1)) - d.y) < d.r;
  // The angle from a to b, and how far apart two angles are, either way.
  const angleTo = (a, b) => Math.atan2(b.y - a.y, b.x - a.x);
  const angleOff = (a, b) => Math.abs(Math.atan2(Math.sin(a - b),
    Math.cos(a - b)));

  // The box of this width and height around a centre.
  const boxAround = (c, w, h) => ({ x0: c.x - w / 2, x1: c.x + w / 2,
    y0: c.y - h / 2, y1: c.y + h / 2 });

  // Where each mark goes, once the nodes are placed. A dot sits at its
  // node's centre. A badge goes where it covers the least, N's and H's
  // first, then the other entities', then the values'. A value's goes
  // outward along its spoke, fanning up to 60 degrees either way if that is
  // taken. An entity's goes to the first of: a clear spot touching it in a
  // gap between its spokes; over the grey link with the widest room on
  // either side, as near as it covers nothing but thin spokes, past the
  // arrowhead; inside the node, if no dot is there; else the spot in a gap
  // covering least. Never beyond the entity's ring of values.
  // picture: { rings, links, sessions, dated, sizes: { id: width },
  //   marks: { badges: [{ id, of, w, h, strong }], dots: [{ id, of }] } },
  // at: { id: { x, y } } of every entity, value and session
  // → { id: { x, y } } of every mark
  function placeMarks(picture, at) {
    const { rings, links, sizes, marks } = picture;
    const box = sessionBox(picture);
    const out = Object.fromEntries(marks.dots.map((d) => [d.id,
      { ...at[d.of] }]));
    const dotted = new Set(marks.dots.map((d) => d.of));
    const entityOf = {};
    for (const e of rings) for (const v of e.values) entityOf[v] = e.id;
    // How far out a node reaches, as what a badge must clear.
    const radius = (id) => sizes[id] / 2 + NODE_CLEAR;

    const discs = Object.keys(sizes).map((id) => ({ ...at[id],
      r: radius(id) }));
    const rects = picture.sessions.map((s) => boxAround(at[s.id], box.w,
      box.h));
    // Only the edges always drawn: the spokes and the links.
    const segs = rings.flatMap((e) => e.values.map((v) => ({ spoke: true,
      ends: [at[e.id], at[v]] }))).concat(links.map((l) => ({ link: l,
      spoke: false, ends: [at[l.source], at[l.target]] })));
    const placed = [];

    // The badge's box at this angle from p, its near edge `dist` out, and
    // what it covers there: skipping the link it lies on, and the spokes if
    // they may run under it.
    function spot(p, ang, dist, { w, h }, { skip = null, spokes = true } = {}) {
      const ux = Math.cos(ang), uy = Math.sin(ang);
      const reach = dist + Math.abs(ux) * w / 2 + Math.abs(uy) * h / 2;
      const c = { x: p.x + ux * reach, y: p.y + uy * reach };
      const rc = boxAround(c, w, h);
      const hit = boxAround(c, w + 2 * STROKE_PAD, h + 2 * STROKE_PAD);
      let cost = 0;
      for (const d of discs) if (discHitsBox(hit, d)) cost += COVER_NODE;
      for (const q of rects) if (boxesHit(hit, q)) cost += COVER_NODE;
      for (const q of placed) if (boxesHit(hit, q)) cost += COVER_BADGE;
      for (const g of segs) {
        if (g.link === skip || (g.spoke && !spokes)) continue;
        if (segmentHitsBox(hit, ...g.ends)) cost += COVER_LINE;
      }
      return { cost, c, rc, dist };
    }

    // A value's badge: outward from its entity, fanned, and stepped out
    // only if every angle covers more than a thin line.
    function valueSpot(id, size) {
      const p = at[id];
      const away = angleTo(at[entityOf[id]], p);
      let best = null;
      for (const extra of FAN_OUT) {
        for (const turn of FAN_TURNS) {
          const s = spot(p, away + turn * FAN_STEP,
            radius(id) + BADGE_GAP + extra, size);
          const score = s.cost + Math.abs(turn) * FAN_TURN_COST +
            extra * FAN_OUT_COST;
          if (!best || score < best.score) best = { ...s, score };
        }
        if (best.cost <= COVER_LINE) break;
      }
      return best;
    }

    // An entity's badge, by the rules above.
    function entitySpot(id, size) {
      const p = at[id];
      const r = radius(id) + BADGE_GAP;
      const ring = rings.find((e) => e.id === id).values;
      // Each edge out of the entity, by its angle, in order round.
      const edges = ring.map((v) => ({ ang: angleTo(p, at[v]), link: null }))
        .concat(links.filter((l) => l.source === id || l.target === id)
          .map((l) => ({ link: l,
            ang: angleTo(p, at[l.source === id ? l.target : l.source]) })))
        .sort((a, b) => a.ang - b.ang);
      // The angles before and after the edge at index i, the way round.
      const before = (i) => (i > 0 ? edges[i - 1].ang :
        edges.at(-1).ang - 2 * Math.PI);
      const after = (i) => (i + 1 < edges.length ? edges[i + 1].ang :
        edges[0].ang + 2 * Math.PI);
      // The farthest out the badge's near edge may be: inside the ring, or
      // just past the arrowhead for an entity with no values.
      const cap = ring.length ? Math.max(r + BADGE_TOUCH, ...ring.map((v) =>
        Math.hypot(at[v].x - p.x, at[v].y - p.y) + radius(v) - RING_INSET)) :
        r + ARROW_CLEAR;
      const gaps = edges.length ? edges.map((e, i) => ({
        mid: (e.ang + after(i)) / 2, width: after(i) - e.ang })) :
        [{ mid: UPPER_RIGHT, width: 2 * Math.PI }];

      // 1. A clear spot in a gap, touching the node; else the gap spot that
      // covers least, kept for rule 3.
      const rho = Math.hypot(size.w, size.h) / 2;
      let clear = null, fallback = null;
      for (const g of gaps) {
        const fits = g.width >= Math.PI ? 0 : rho / Math.sin(g.width / 2) - rho;
        const dists = new Set([r, Math.min(cap, Math.max(r, fits)),
          (r + cap) / 2]);
        for (const dist of dists) {
          const s = spot(p, g.mid, dist, size);
          const bias = (dist - r) * GAP_OUT_COST +
            angleOff(g.mid, UPPER_RIGHT) * GAP_TURN_COST -
            g.width * GAP_ROOM_GAIN;
          if (s.cost === 0 && dist <= r + BADGE_TOUCH &&
            (!clear || bias < clear.bias)) clear = { ...s, bias };
          if (!fallback || s.cost + bias < fallback.score) {
            fallback = { ...s, score: s.cost + bias };
          }
        }
      }
      if (clear) return clear;

      // 2. Over a link: the one with the most room to its neighbouring
      // edges, as near as it covers nothing.
      let onLink = null;
      edges.forEach((e, i) => {
        if (!e.link) return;
        const room = edges.length > 1 ?
          Math.min(e.ang - before(i), after(i) - e.ang) : Math.PI;
        const from = e.link.target === id ? r + ARROW_CLEAR : r;
        for (let dist = from; dist <= Math.min(cap, from + LINK_REACH);
          dist += LINK_STEP) {
          const s = spot(p, e.ang, dist, size, { skip: e.link, spokes: false });
          if (s.cost > 0) continue;
          const roomier = !onLink || room > onLink.room + SAME_ANGLE;
          const nearer = onLink && Math.abs(room - onLink.room) <= SAME_ANGLE &&
            dist < onLink.dist;
          if (roomier || nearer) onLink = { ...s, room };
          break;
        }
      });
      if (onLink) return onLink;

      // 3. Inside the node, unless its dot is there.
      if (dotted.has(id)) return fallback;
      return { c: { ...p }, rc: boxAround(p, size.w, size.h) };
    }

    const isValue = (b) => (b.of in entityOf ? 1 : 0);
    const order = [...marks.badges].sort((a, b) => b.strong - a.strong ||
      isValue(a) - isValue(b));
    for (const b of order) {
      const s = isValue(b) ? valueSpot(b.of, b) : entitySpot(b.of, b);
      placed.push(s.rc);
      out[b.id] = s.c;
    }
    return out;
  }

  // The viewport that puts a model box in the middle of an area of the
  // canvas, as large as fits inside the padding and the zoom limits. The
  // library's own fit takes the whole canvas, under whatever floats on it.
  function fitInto(box, area, { pad, minZoom, maxZoom }) {
    const zoom = Math.min(maxZoom, Math.max(minZoom, Math.min(
      (area.w - 2 * pad) / (box.x2 - box.x1),
      (area.h - 2 * pad) / (box.y2 - box.y1))));
    return { zoom, pan: {
      x: area.x + area.w / 2 - zoom * (box.x1 + box.x2) / 2,
      y: area.y + area.h / 2 - zoom * (box.y1 + box.y2) / 2 } };
  }

  return {
    // For the page, which draws the boxes the layout places and fits them in
    // view; the two sizes for the tests.
    layout, sessionBox, fitInto, SESSION_BOX, DATED_BOX,
    // For the stage tests, whose geometry fill and untangle would disturb.
    ringSlots, placeSessions, fillFrame, untangle, placeMarks,
    NODE_CLEAR, BADGE_GAP, BADGE_TOUCH, ARROW_CLEAR,
    LINK_CLEAR, THROUGH_SLACK, OVERLAP_SLACK, OVERLAP_COST,
  };
})();
