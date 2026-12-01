"use strict";

// What the graph viewer draws, worked out from the viewer export alone: the
// elements as Cytoscape's element JSON, the records behind them, each
// session's block, and what a selection keeps, as sets of element ids. It
// touches neither the page nor a live graph; the page draws what it returns.
const GraphPicture = (() => {
  // Five hues far apart, one per entity type in the pack's declared order,
  // so a type keeps its colour from one scenario to the next.
  const TYPE_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"];
  // One hue, light to dark: a longer session is darker.
  const TIER_FILL = { short: "#f7f5ef", medium: "#dcd6c6", long: "#b3aa93" };
  // A tier the page doesn't know is drawn grey, on the canvas and the strip.
  const tierFill = (tierName) => TIER_FILL[tierName] || "#eee";
  // A session's name on the canvas, the strip and the panels.
  const sessionLabel = (index) => "S-" + String(index).padStart(2, "0");
  // A session's node id.
  const sessionId = (index) => "ses:" + index;
  // The one shape of export this script reads; the export names its own.
  const SCHEMA = "graph-viewer-export/2";
  // Why the page can't draw the export, or null if it can.
  function schemaFault(exported) {
    const schema = exported.schema;
    if (schema === SCHEMA) return null;
    if (schema == null) {
      return `the export names no schema; this page reads ${SCHEMA}`;
    }
    return `the export is ${schema}; this page reads ${SCHEMA}`;
  }

  // The element id of each kind of edge. The ids are this script's own: the
  // page reads them only out of what the script returns.
  const relId = (v) => "r:" + v;
  const occId = (v) => "oc:" + v;
  const saidId = (v, s) => "sd:" + v + ":" + s;
  const chainId = (v) => "ch:" + v;
  const linkId = (l) => "l:" + l.source + ":" + l.relation;
  const touchId = (s, entity) => "t:" + s + ":" + entity;

  // Each session's block, as ids in the export's order: the entities it
  // created, the values that occurred in it, the values it mentioned and the
  // links it created.
  // D: the viewer export → { index: { entities, values, mentions, links } }
  function blocksOf(D) {
    const blocks = Object.fromEntries(D.sessions.map((s) => [s.index,
      { entities: [], values: [], mentions: [], links: [] }]));
    for (const e of D.entities) blocks[e.session].entities.push(e.id);
    for (const v of D.values) {
      blocks[v.session].values.push(v.id);
      for (const s of v.said_in) blocks[s].mentions.push(v.id);
    }
    for (const l of D.links) blocks[l.session].links.push(linkId(l));
    return blocks;
  }

  // A session's edges to entities, for what concerns the entity itself:
  // "born" where it created the entity, "said-only" where it mentioned a
  // value of it and didn't create it. A new value of an older entity is the
  // value's business: the session reaches it by the value's own edge.
  // → [{ entity, how }]
  function touchesOf(block, entityOf) {
    const how = new Map(block.entities.map((e) => [e, "born"]));
    for (const v of block.mentions) {
      if (!how.has(entityOf[v])) how.set(entityOf[v], "said-only");
    }
    return [...how].map(([entity, h]) => ({ entity, how: h }));
  }

  // The entities a session reached, for the layout's pull: "made" if it
  // created the entity or gave it a value, else "mentioned" if it only
  // re-said a value of it. → [{ entity, how }]
  function reachOf(block, entityOf) {
    const how = new Map(block.entities.map((e) => [e, "made"]));
    for (const v of block.values) how.set(entityOf[v], "made");
    for (const v of block.mentions) {
      if (!how.has(entityOf[v])) how.set(entityOf[v], "mentioned");
    }
    return [...how].map(([entity, h]) => ({ entity, how: h }));
  }

  // The picture of one viewer export: what to draw, the records behind it,
  // and the lookups the page's panels and selection read.
  function of(D) {
    const typeColor = Object.fromEntries(D.entity_types.map((t, i) =>
      [t.name, TYPE_COLORS[i % TYPE_COLORS.length]]));
    const colorOf = Object.fromEntries(D.entities.map((e) =>
      [e.id, typeColor[e.type]]));
    const entityOf = Object.fromEntries(D.values.map((v) => [v.id, v.entity]));
    const blocks = blocksOf(D);

    const records = {};
    for (const e of D.entities) records[e.id] = { kind: "entity", row: e };
    for (const v of D.values) records[v.id] = { kind: "value", row: v };
    for (const s of D.sessions) {
      records[sessionId(s.index)] = { kind: "session", row: s };
    }
    for (const l of D.links) records[linkId(l)] = { kind: "link", row: l };

    const els = D.entities.map((e) => ({ group: "nodes",
      classes: "entity" + (e.terminal ? " terminal" : ""),
      data: { id: e.id, color: colorOf[e.id] } }));
    // Every version is its own node, in the export's order: by relation, then
    // along the update chain. Each hangs off its entity, off the session it
    // occurred in and off each session that mentioned it, and a dashed arrow
    // runs to it from the version it replaced.
    const chains = Object.fromEntries(D.entities.map((e) => [e.id, {}]));
    const rings = D.entities.map((e) => ({ id: e.id, values: [] }));
    const ringOf = Object.fromEntries(rings.map((r) => [r.id, r]));
    for (const v of D.values) {
      const color = colorOf[v.entity];
      ringOf[v.entity].values.push(v.id);
      els.push({ group: "nodes",
        classes: "value" + (v.latest ? " latest" : "") +
          (v.said_in.length ? " mentioned" : ""),
        data: { id: v.id, color } });
      els.push({ group: "edges", classes: "rel",
        data: { id: relId(v.id), source: v.entity, target: v.id, color } });
      els.push({ group: "edges", classes: "occ", data: { id: occId(v.id),
        source: sessionId(v.session), target: v.id } });
      for (const s of v.said_in) {
        els.push({ group: "edges", classes: "said", data: {
          id: saidId(v.id, s), source: v.id, target: sessionId(s) } });
      }

      const chain = (chains[v.entity][v.relation] ||= []);
      if (chain.length) {
        els.push({ group: "edges", classes: "chain", data: {
          id: chainId(v.id), source: chain.at(-1).id, target: v.id, color } });
      }
      chain.push(v);
    }

    const linksOut = Object.fromEntries(D.entities.map((e) => [e.id, []]));
    const linksIn = Object.fromEntries(D.entities.map((e) => [e.id, []]));
    for (const l of D.links) {
      linksOut[l.source].push(l);
      linksIn[l.target].push(l);
      els.push({ group: "edges", classes: "link", data: {
        id: linkId(l), source: l.source, target: l.target } });
    }

    for (const s of D.sessions) {
      els.push({ group: "nodes", classes: "session", data: {
        id: sessionId(s.index), label: sessionLabel(s.index),
        fill: tierFill(s.tier_name) } });
    }
    // Drawn here, not edges of the graph: a summary of the session's block.
    const touches = Object.fromEntries(D.sessions.map((s) =>
      [s.index, touchesOf(blocks[s.index], entityOf)]));
    for (const s of D.sessions) {
      for (const t of touches[s.index]) {
        els.push({ group: "edges", classes: "touch " + t.how, data: {
          id: touchId(s.index, t.entity), source: sessionId(s.index),
          target: t.entity } });
      }
    }

    // Every element's edges, by the id of a node at either end.
    const edgesAt = {};
    for (const el of els) {
      if (el.group === "nodes") edgesAt[el.data.id] = [];
    }
    for (const el of els) {
      if (el.group !== "edges") continue;
      edgesAt[el.data.source].push(el.data);
      edgesAt[el.data.target].push(el.data);
    }

    // What a session's selection keeps: its edges to entities and those
    // entities; through each, the values of its block; a value of its block
    // whose entity it has no edge to, by the value's own session edge. Not
    // the links it created: each runs out of an entity it created, so they
    // would say nothing its born edges don't. The value edges it reaches only
    // by a mention are said here: a value that occurred in it too is its own.
    function sessionSelection(index) {
      const block = blocks[index];
      const ids = new Set([sessionId(index)]);
      const reached = new Set();

      for (const t of touches[index]) {
        ids.add(touchId(index, t.entity)).add(t.entity);
        reached.add(t.entity);
      }
      for (const v of block.values) {
        ids.add(reached.has(entityOf[v]) ? relId(v) : occId(v)).add(v);
      }

      // A mention's entity is always reached: by a said-only edge if not born.
      for (const v of block.mentions) ids.add(relId(v)).add(v);

      const own = new Set(block.values);
      const saidHere = block.mentions.filter((v) => !own.has(v)).map(relId);
      return { ids, saidHere: new Set(saidHere) };
    }

    // What selecting the node with this id keeps lit, as element ids. An
    // entity or a value brings its edges and the nodes at their far ends,
    // nothing further out; a session brings its block.
    // → { ids: Set, saidHere: Set of value edges reached by a mention }
    function selection(id) {
      if (records[id].kind === "session") {
        return sessionSelection(records[id].row.index);
      }
      const ids = new Set([id]);
      for (const e of edgesAt[id]) ids.add(e.id).add(e.source).add(e.target);
      return { ids, saidHere: new Set() };
    }

    return {
      scenario: D,
      elements: els,
      records,
      typeColor,
      chains,
      blocks,
      linksOut,
      linksIn,
      // For the layout: each entity and its value ids in the export's order,
      // which the ring keeps; the links; and the entities each session
      // reached and how.
      rings,
      links: D.links.map((l) => ({ source: l.source, target: l.target })),
      sessions: D.sessions.map((s) => ({ id: sessionId(s.index),
        reach: reachOf(blocks[s.index], entityOf) })),
      selection,
    };
  }

  return { of, sessionId, sessionLabel, tierFill, schemaFault, SCHEMA,
    TYPE_COLORS, TIER_FILL };
})();
