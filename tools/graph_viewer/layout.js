"use strict";

// The graph viewer's layout, as functions of plain data that return
// positions: the page hands in what to place and applies what comes back.
const GraphLayout = (() => {
  const RING_GAP = 14;     // px between neighbouring values on a ring
  const RING_MARGIN = 12;  // px of an entity's disc beyond its ring
  const LINK_CLEAR = 9;    // px a value keeps from a link's line
  // Ring slots a link's clearance costs, so fCoSE sizes the disc it gets.
  const SLOTS_PER_LINK = 1.3;
  // How hard a session pulls the entities it touched together. Tried 0 (off),
  // 0.01, 0.03 and 0.08: stronger puts sessions nearer their entities and
  // leaves more tangles to undo; 0.03 is the balance chosen between them.
  const SESSION_PULL = 0.03;
  const PULL_LENGTH = 120;  // px a session's pull would rest at
  const SESSION_BOX = { w: 30, h: 16 };  // px of a session's drawn box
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
  const sessionId = (index) => "ses:" + index;

  // Each session of the export and the entities it touched: created, gave a
  // value to or re-said a value of, a re-saying alone pulling more weakly.
  // A mention covers only the values it re-said, so it is read per value.
  // D: the viewer export → [{ id, touched: [{ entity, w }] }]
  function sessionTouches(D) {
    const touched = Object.fromEntries(D.sessions.map((s) =>
      [s.index, new Map()]));
    for (const e of D.entities) touched[e.session].set(e.id, CREATE_PULL);
    for (const v of D.values) touched[v.session].set(v.entity, CREATE_PULL);
    // Only after every creation is in, so a re-saying never takes the place
    // of a creation by the same session.
    for (const v of D.values) {
      for (const s of v.said_in) {
        if (!touched[s].has(v.entity)) touched[s].set(v.entity, MENTION_PULL);
      }
    }
    return D.sessions.map((s) => ({ id: sessionId(s.index),
      touched: [...touched[s.index]].map(([entity, w]) => ({ entity, w })) }));
  }

  // The smallest ring that seats k values RING_GAP apart.
  const ringRadius = (k) => Math.max(26, k * RING_GAP / (2 * Math.PI));

  // Spread the entities and sessions, each a disc of its own diameter, with
  // fCoSE: the one place the library is reached. A link is a short, stiff
  // spring, so linked entities end up next to each other; a session's pull
  // is a long, weak one, so the entities it touched drift together.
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

  // Each session goes to the grid spot with the least total distance to the
  // entities it touched, weighted, among spots clear of every ring, link line
  // and session already placed. Busiest first, so the sessions that touched
  // most get the spots nearest their entities. A session that touched
  // nothing goes to the grid's corner; one with no free spot left keeps the
  // place physics gave it.
  // sessions: [{ id, touched: [{ entity, w }] }], at: { id: { x, y } },
  // discs: [{ x, y, r }], segs: [[{ x, y }, { x, y }]] → { id: { x, y } }
  function placeSessions(sessions, at, discs, segs) {
    const W = SESSION_BOX.w + SESSION_ROOM, H = SESSION_BOX.h + SESSION_ROOM;
    const PAD = SESSION_PAD;
    const xs = discs.map((d) => d.x), ys = discs.map((d) => d.y);
    const x0 = Math.min(...xs) - GRID_MARGIN;
    const x1 = Math.max(...xs) + GRID_MARGIN;
    const y0 = Math.min(...ys) - GRID_MARGIN;
    const y1 = Math.max(...ys) + GRID_MARGIN;
    const spots = [];
    for (let x = x0; x <= x1; x += SESSION_STEP) {
      for (let y = y0; y <= y1; y += SESSION_STEP) {
        if (discs.some((d) => Math.hypot(d.x - x, d.y - y) <
          d.r + W / 2 + PAD)) continue;
        if (segs.some(([a, b]) => toSegment(x, y, a, b) < H / 2 + PAD)) {
          continue;
        }
        spots.push({ x, y });
      }
    }

    const placed = [], out = {};
    const order = [...sessions].sort((a, b) =>
      b.touched.length - a.touched.length);
    for (const s of order) {
      let best = null, bestCost = Infinity;
      for (const p of spots) {
        let cost = s.touched.length ? 0 : Math.hypot(p.x - x0, p.y - y0);
        for (const t of s.touched) {
          cost += t.w * Math.hypot(at[t.entity].x - p.x, at[t.entity].y - p.y);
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
  // Sessions join the simulation, pulling on the entities they touched, and
  // are moved last to free spots near those entities. Before the rings go
  // on, the entities are shaped to the canvas's proportions; the sessions are
  // not, as they are placed afresh.
  // entities: [{ id, values: [value id in chain order] }],
  // links: [{ source, target }],
  // sessions: [{ id, touched: [{ entity, w: how hard it pulls }] }],
  // canvas: { w, h } → { id: { x, y } } for every entity, value and session
  function layout(entities, links, sessions, canvas) {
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
    const at = force(entities.map((e) => ({ id: e.id, size: sizes[e.id] }))
      .concat(sessions.map((s) => ({ id: s.id,
        size: SESSION_BOX.w + SESSION_ROOM }))), links, pulls);

    Object.assign(at, fillFrame(entities.map((e) => ({ id: e.id,
      x: at[e.id].x, y: at[e.id].y, r: sizes[e.id] / 2 })), canvas));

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
    Object.assign(at, placeSessions(sessions, at, discs, segs));
    return at;
  }

  // sessionTouches, SESSION_BOX and sessionId for the page, which draws the
  // boxes the layout places; ringSlots, placeSessions, fillFrame,
  // MENTION_PULL and LINK_CLEAR for the tests.
  return { layout, sessionTouches, SESSION_BOX, sessionId, ringSlots,
    placeSessions, fillFrame, MENTION_PULL, LINK_CLEAR };
})();
