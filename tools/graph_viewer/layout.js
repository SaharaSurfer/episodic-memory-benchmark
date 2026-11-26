"use strict";

// The graph viewer's layout, as functions of plain data that return
// positions: the page hands in what to place and applies what comes back.
const GraphLayout = (() => {
  const RING_GAP = 14;     // px between neighbouring values on a ring
  const RING_MARGIN = 12;  // px of an entity's disc beyond its ring

  // The smallest ring that seats k values RING_GAP apart.
  const ringRadius = (k) => Math.max(26, k * RING_GAP / (2 * Math.PI));

  // Spread the entities, each a disc of its own diameter, with fCoSE: the
  // one place the library is reached.
  // entities: [{ id, size }] → { id: { x, y } }
  function forceEntities(entities) {
    const sim = cytoscape({ headless: true, styleEnabled: true,
      style: [{ selector: "node", style: { width: "data(w)",
        height: "data(w)" } }],
      elements: entities.map((e) => ({ group: "nodes",
        data: { id: e.id, w: e.size } })) });
    sim.layout({ name: "fcose", animate: false, fit: false, randomize: true,
      quality: "proof", nodeDimensionsIncludeLabels: false,
      nodeSeparation: 60, gravity: 0.25, numIter: 2500, packComponents: true,
      nodeRepulsion: 16000 }).run();

    const at = {};
    sim.nodes().forEach((n) => {
      at[n.id()] = { x: n.position("x"), y: n.position("y") };
    });
    sim.destroy();
    return at;
  }

  // The values evenly around their entity's centre, in the order given, so
  // the versions of one pair sit next to each other.
  // → { id: { x, y } }
  function ring(centre, values) {
    const r = ringRadius(values.length), at = {};
    // Rounding can leave one slot too few; never seat two values on one.
    const n = Math.max(values.length, Math.floor(2 * Math.PI * r / RING_GAP));
    values.forEach((id, i) => {
      const a = Math.floor(i * n / values.length) / n * 2 * Math.PI;
      at[id] = { x: centre.x + r * Math.cos(a), y: centre.y + r * Math.sin(a) };
    });
    return at;
  }

  // Physics places the entities; each entity's values go on a ring around
  // it. With the values in the simulation too, the layout took about ten
  // seconds at 32 sessions and links cut through other entities' values, so
  // fCoSE spreads the entities alone, each as large as the disc its ring
  // will occupy, and the rings are placed afterwards.
  // entities: [{ id, values: [value id in chain order] }]
  // → { id: { x, y } } for every entity and value
  function layout(entities) {
    const at = forceEntities(entities.map((e) => ({ id: e.id,
      size: 2 * (ringRadius(e.values.length) + RING_MARGIN) })));
    for (const e of entities) Object.assign(at, ring(at[e.id], e.values));
    return at;
  }

  return { layout };
})();
