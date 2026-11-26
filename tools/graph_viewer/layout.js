"use strict";

// The graph viewer's layout, as functions of plain data that return
// positions: the page hands in what to place and applies what comes back.
const GraphLayout = (() => {
  const RING_GAP = 14;     // px between neighbouring values on a ring
  const RING_MARGIN = 12;  // px of an entity's disc beyond its ring
  const LINK_CLEAR = 9;    // px a value keeps from a link's line
  // Ring slots a link's clearance costs, so fCoSE sizes the disc it gets.
  const SLOTS_PER_LINK = 1.3;

  // The smallest ring that seats k values RING_GAP apart.
  const ringRadius = (k) => Math.max(26, k * RING_GAP / (2 * Math.PI));

  // Spread the entities, each a disc of its own diameter, with fCoSE: the
  // one place the library is reached. A link is a short, stiff spring, so
  // linked entities end up next to each other.
  // entities: [{ id, size }], links: [{ source, target }] → { id: { x, y } }
  function forceEntities(entities, links) {
    const sim = cytoscape({ headless: true, styleEnabled: true,
      style: [{ selector: "node", style: { width: "data(w)",
        height: "data(w)" } }],
      elements: entities.map((e) => ({ group: "nodes",
        data: { id: e.id, w: e.size } }))
        .concat(links.map((l, i) => ({ group: "edges",
          data: { id: "l" + i, source: l.source, target: l.target } }))) });
    sim.layout({ name: "fcose", animate: false, fit: false, randomize: true,
      quality: "proof", nodeDimensionsIncludeLabels: false,
      nodeSeparation: 60, gravity: 0.25, numIter: 2500, packComponents: true,
      nodeRepulsion: 16000, idealEdgeLength: 30, edgeElasticity: 0.45 }).run();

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
  // → { id: { x, y } }
  function ring(centre, values, linkAngles) {
    const { r, angles } = ringSlots(values.length, linkAngles), at = {};
    values.forEach((id, i) => {
      at[id] = { x: centre.x + r * Math.cos(angles[i]),
        y: centre.y + r * Math.sin(angles[i]) };
    });
    return at;
  }

  // Physics places the entities; each entity's values go on a ring around
  // it. With the values in the simulation too, the layout took about ten
  // seconds at 32 sessions and links cut through other entities' values, so
  // fCoSE spreads the entities and their links alone, each entity as large
  // as the disc its ring will occupy, and the rings are placed afterwards.
  // A link takes room on the ring, so each one makes the disc larger.
  // entities: [{ id, values: [value id in chain order] }],
  // links: [{ source, target }]
  // → { id: { x, y } } for every entity and value
  function layout(entities, links) {
    const linksOf = Object.fromEntries(entities.map((e) => [e.id, []]));
    for (const l of links) {
      linksOf[l.source].push(l.target);
      linksOf[l.target].push(l.source);
    }
    const at = forceEntities(entities.map((e) => ({ id: e.id,
      size: 2 * (ringRadius(e.values.length +
        SLOTS_PER_LINK * linksOf[e.id].length) +
        RING_MARGIN) })), links);

    for (const e of entities) {
      const p = at[e.id];
      const linkAngles = linksOf[e.id].map((other) =>
        Math.atan2(at[other].y - p.y, at[other].x - p.x));
      Object.assign(at, ring(p, e.values, linkAngles));
    }
    return at;
  }

  // ringSlots and LINK_CLEAR for the tests; the page needs layout alone.
  return { layout, ringSlots, LINK_CLEAR };
})();
