"use strict";

// What the graph viewer draws, worked out from the viewer export alone: the
// elements as Cytoscape's element JSON, the records behind them, each
// session's block, and what a selection keeps, as sets of element ids. It
// touches neither the page nor a live graph; the page draws what it returns.
const GraphPicture = (() => {
  // Five hues far apart, one per entity type in the pack's declared order,
  // so a type keeps its colour from one scenario to the next.
  const TYPE_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"];
  // A colour per role, in the order the export lists a node's roles. No six
  // hues stay apart from each other for every reader, so the closest pair
  // goes to named, which is one entity, and decoy; the tip names a node's
  // roles too.
  const ROLE_COLORS = { named: "#e34948", holder: "#eda100",
    path: "#1baf7a", lure: "#2a78d6", lookalike: "#008300",
    decoy: "#e87ba4" };
  // The legend's name for each role: N and H are the letters a challenge's
  // named entity and holder go by.
  const ROLE_NAMES = { named: "N · named", holder: "H · holder",
    path: "path", lure: "lure", lookalike: "lookalike", decoy: "decoy" };
  // A node with no role recedes under the role colouring.
  const NO_ROLE = "#c9c8c3";
  // One hue, light to dark: a longer session is darker.
  const TIER_FILL = { short: "#f7f5ef", medium: "#dcd6c6", long: "#b3aa93" };
  // A tier the page doesn't know is drawn grey, on the canvas and the strip.
  const tierFill = (tierName) => TIER_FILL[tierName] || "#eee";
  // A session's name on the canvas, the strip and the panels.
  const sessionLabel = (index) => "S-" + String(index).padStart(2, "0");
  // A session's node id.
  const sessionId = (index) => "ses:" + index;
  // The one shape of export this script reads; the export names its own.
  const SCHEMA = "graph-viewer-export/4";
  // Why the page can't draw the export, or null if it can.
  function schemaFault(exported) {
    const schema = exported.schema;
    if (schema === SCHEMA) return null;
    if (schema == null) {
      return `the export names no schema; this page reads ${SCHEMA}`;
    }
    return `the export is ${schema}; this page reads ${SCHEMA}`;
  }

  // The export from the server's text. A seed past what a number holds
  // exactly, as a redrawn backbone's forked one is, is kept as its digits,
  // so the page shows and asks for that seed and no neighbour of it.
  const parseExport = (text) => JSON.parse(text, (key, value, context) =>
    key === "seed" && !Number.isSafeInteger(value) && context?.source
      ? context.source : value);

  // The element id of each kind of edge. The ids are this script's own: the
  // page reads them only out of what the script returns.
  const relId = (v) => "r:" + v;
  const occId = (v) => "oc:" + v;
  const saidId = (v, s) => "sd:" + v + ":" + s;
  const chainId = (v) => "ch:" + v;
  const linkId = (l) => "l:" + l.source + ":" + l.relation;
  const touchId = (s, entity) => "t:" + s + ":" + entity;

  // A selection is named by its key: a node's id, or one of these for an
  // entity type or a challenge role, which the side panel's buttons select.
  const TYPE_KEY = "type:";
  const ROLE_KEY = "role:";
  const typeKey = (name) => TYPE_KEY + name;
  const roleKey = (role) => ROLE_KEY + role;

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

  // A pair's chain as its places, in order, each a list of value rows. A
  // contested pair's two values have no order between them, so they share
  // one place; only the last place can hold two, since they end the chain.
  function placesOf(chain) {
    const places = [];
    for (const v of chain) {
      const last = places.at(-1);
      if (v.contested && last?.some((w) => w.id === v.contested)) {
        last.push(v);
      } else places.push([v]);
    }
    return places;
  }

  // A pair's chain as the panels say it, one place after another, joined by
  // arrows: a contested pair's two values in braces at one place. `say` says
  // each version.
  const chainText = (chain, say) => placesOf(chain).map((place) => {
    const versions = place.map(say);
    return place.length > 1 ? `contested {${versions.join(" · ")}}` :
      versions[0];
  }).join(" → ");

  // The cell's axes, in the order the grid lists them.
  const AXES = ["versions", "mode", "lures", "status", "hops"];

  // The challenge row as the panel reads it: the levels in the grid's order,
  // "latest" for a missing cue, and each gold node's value looked up; null
  // with no challenge.
  function challengePanel(row, records) {
    if (!row) return null;
    const absence = row.absence && { sourceLure: row.absence.source_lure,
      falseAnchor: row.absence.false_anchor,
      editedPart: row.absence.edited_part };
    return {
      levels: AXES.map((axis) => [axis, row.cell[axis]]),
      selector: row.selector,
      cue: row.cue ?? "latest",
      named: row.named,
      holder: row.holder,
      gold: row.gold.map((id) => ({ id, value: records[id].row.value,
        session: records[id].row.session })),
      absence,
    };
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
    // A backbone's export has no roles; a hand-built one may lack the key.
    const roles = D.roles || {};
    const byRole = Object.keys(roles).length > 0;
    const isDelta = (id) => roles[id]?.origin === "delta";
    // " delta" for an element of what challenge construction injected.
    const deltaClass = (injected) => (injected ? " delta" : "");
    // A node's colours under the role colouring: its first role's, and its
    // second's as a ring; none at all for a backbone. A rare third, as a
    // decoy-made lure's path end, shows only in the tip.
    function roleData(id) {
      if (!byRole) return {};
      const [first, second] = roles[id]?.roles || [];
      const data = { roleColor: ROLE_COLORS[first] || NO_ROLE };
      if (second) data.ring = ROLE_COLORS[second];
      return data;
    }
    // The sessions the oracle scope keeps; none on a backbone.
    const oracle = new Set(D.challenge?.oracle_sessions || []);
    const dateOf = Object.fromEntries(D.sessions.map((s) =>
      [s.index, s.date ?? null]));
    // A challenge dates every session and a backbone none, so a picture is
    // dated or not as a whole, and its session boxes sized to match.
    const dated = D.sessions.some((s) => dateOf[s.index] !== null);
    // A session's label, then its date after the separator where it has one.
    const withDate = (index, separator) => sessionLabel(index) +
      (dateOf[index] === null ? "" : separator + dateOf[index]);
    // In the tip and the panels, on one line.
    const sessionName = (index) => withDate(index, " · ");
    // On two lines, the date under the label, for the canvas's box and the
    // strip's, which stay narrow.
    const sessionLines = (index) => withDate(index, "\n");
    const roleCounts = Object.fromEntries(Object.keys(ROLE_COLORS).map(
      (r) => [r, 0]));
    for (const row of Object.values(roles)) {
      for (const r of row.roles) roleCounts[r] += 1;
    }
    const typeCounts = Object.fromEntries(D.entity_types.map((t) =>
      [t.name, 0]));
    for (const e of D.entities) typeCounts[e.type] += 1;

    const records = {};
    for (const e of D.entities) records[e.id] = { kind: "entity", row: e };
    for (const v of D.values) records[v.id] = { kind: "value", row: v };
    for (const s of D.sessions) {
      records[sessionId(s.index)] = { kind: "session", row: s };
    }
    for (const l of D.links) records[linkId(l)] = { kind: "link", row: l };

    const els = D.entities.map((e) => ({ group: "nodes",
      classes: "entity" + (e.terminal ? " terminal" : "") +
        deltaClass(isDelta(e.id)),
      data: { id: e.id, color: colorOf[e.id], ...roleData(e.id) } }));
    // Every version is its own node, in the export's order: by relation, then
    // along the update chain. Each hangs off its entity, off the session it
    // occurred in and off each session that mentioned it, and a dashed arrow
    // runs to it from the version it replaced: to each of a contested pair's
    // two from the version before them, and none between them.
    const chains = Object.fromEntries(D.entities.map((e) => [e.id, {}]));
    const rings = D.entities.map((e) => ({ id: e.id, values: [] }));
    const ringOf = Object.fromEntries(rings.map((r) => [r.id, r]));
    for (const v of D.values) {
      const color = colorOf[v.entity];
      // A value's edges are injected with it. A base value re-said by an
      // injected record keeps a base edge: the export doesn't tell them apart.
      const delta = deltaClass(isDelta(v.id));
      ringOf[v.entity].values.push(v.id);
      els.push({ group: "nodes",
        classes: "value" + (v.latest ? " latest" : "") +
          (v.said_in.length ? " mentioned" : "") + delta,
        data: { id: v.id, color, ...roleData(v.id) } });
      els.push({ group: "edges", classes: "rel" + delta,
        data: { id: relId(v.id), source: v.entity, target: v.id, color } });
      els.push({ group: "edges", classes: "occ" + delta, data: {
        id: occId(v.id), source: sessionId(v.session), target: v.id } });
      for (const s of v.said_in) {
        els.push({ group: "edges", classes: "said" + delta, data: {
          id: saidId(v.id, s), source: v.id, target: sessionId(s) } });
      }

      (chains[v.entity][v.relation] ||= []).push(v);
    }
    for (const relations of Object.values(chains)) {
      for (const chain of Object.values(relations)) {
        const places = placesOf(chain);
        for (let i = 1; i < places.length; i++) {
          const before = places[i - 1].at(-1);
          for (const v of places[i]) {
            els.push({ group: "edges",
              classes: "chain" + deltaClass(isDelta(v.id)), data: {
                id: chainId(v.id), source: before.id, target: v.id,
                color: colorOf[v.entity] } });
          }
        }
      }
    }

    const linksOut = Object.fromEntries(D.entities.map((e) => [e.id, []]));
    const linksIn = Object.fromEntries(D.entities.map((e) => [e.id, []]));
    for (const l of D.links) {
      linksOut[l.source].push(l);
      linksIn[l.target].push(l);
      // A link is written by its source's INIT, so it was injected with it.
      els.push({ group: "edges", classes: "link" + deltaClass(
        isDelta(l.source)), data: {
        id: linkId(l), source: l.source, target: l.target } });
    }

    for (const s of D.sessions) {
      els.push({ group: "nodes",
        classes: "session" + (oracle.has(s.index) ? " oracle" : ""), data: {
          id: sessionId(s.index), label: sessionLines(s.index),
          fill: tierFill(s.tier_name) } });
    }
    // Drawn here, not edges of the graph: a summary of the session's block.
    const touches = Object.fromEntries(D.sessions.map((s) =>
      [s.index, touchesOf(blocks[s.index], entityOf)]));
    for (const s of D.sessions) {
      const mentions = blocks[s.index].mentions;
      for (const t of touches[s.index]) {
        // Injected if the entity was, or if what the session re-said of it
        // was: an injected value is only ever re-said by an injected record.
        const injected = isDelta(t.entity) || mentions.some((v) =>
          entityOf[v] === t.entity && isDelta(v));
        els.push({ group: "edges", classes: "touch " + t.how +
          deltaClass(injected), data: {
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

    // What a type's selection keeps: its entities, their values, and the
    // edges with both ends among those, so no session.
    function typeSelection(name) {
      const nodes = new Set(D.entities.filter((e) => e.type === name)
        .map((e) => e.id));
      for (const v of D.values) if (nodes.has(v.entity)) nodes.add(v.id);
      const ids = new Set(nodes);
      for (const el of els) {
        if (el.group === "edges" && nodes.has(el.data.source) &&
          nodes.has(el.data.target)) ids.add(el.data.id);
      }
      return ids;
    }

    // Whether a selection's key names a node, rather than an entity type or
    // a challenge role. A node's id is looked up first, so that no export's
    // id can pass for another kind of key.
    const isNode = (key) => key !== null && key in records;

    // What a challenge role's selection keeps: the nodes holding it.
    const roleSelection = (role) => new Set(Object.keys(roles).filter((id) =>
      roles[id].roles.includes(role)));

    // What selecting this key keeps lit, as element ids. An entity or a
    // value brings its edges and the nodes at their far ends, nothing further
    // out; a session brings its block; a type brings its entities and their
    // values; a challenge role the nodes holding it, with no edge. A key of
    // none of these kinds keeps nothing.
    // → { ids: Set, saidHere: Set of value edges reached by a mention }
    function selection(key) {
      const none = new Set();
      if (!isNode(key)) {
        let ids = none;
        if (key.startsWith(TYPE_KEY)) {
          ids = typeSelection(key.slice(TYPE_KEY.length));
        } else if (key.startsWith(ROLE_KEY)) {
          ids = roleSelection(key.slice(ROLE_KEY.length));
        }
        return { ids, saidHere: none };
      }

      if (records[key].kind === "session") {
        return sessionSelection(records[key].row.index);
      }

      const ids = new Set([key]);
      for (const e of edgesAt[key]) ids.add(e.id).add(e.source).add(e.target);
      return { ids, saidHere: none };
    }

    return {
      scenario: D,
      elements: els,
      records,
      typeColor,
      // Whether the export is a challenge's, so the page can colour by role,
      // and how many nodes hold each role.
      byRole,
      roleCounts,
      // How many entities each type holds, and how many nodes construction
      // injected; none on a backbone.
      typeCounts,
      injectedCount: Object.keys(roles).filter(isDelta).length,
      // Whether the sessions are dated, and each session's name with its date.
      dated,
      sessionName,
      sessionLines,
      // Whether the export names an oracle session set, and whether this
      // session is in it.
      hasOracle: oracle.size > 0,
      oracleCount: oracle.size,
      isOracle: (index) => oracle.has(index),
      // What the challenge panel shows; null with no challenge.
      challenge: challengePanel(D.challenge, records),
      // A node's roles and whether it was injected; null on a backbone.
      roleOf: (id) => (roles[id] ?
        { roles: roles[id].roles, injected: isDelta(id) } : null),
      chains,
      // Where a value stands in its chain, as the value panel says it: its
      // place of how many and whether it is latest, or for a contested one
      // the other value, said by `say`, which it has no order with.
      standing: (v, say) => (v.contested ?
        `contested with ${say(records[v.contested].row)}` :
        `${v.version} of ${v.versions} (${v.latest ? "latest" : "stale"})`),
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
      isNode,
      selection,
    };
  }

  return { of, chainText, sessionId, sessionLabel, tierFill, schemaFault,
    parseExport, typeKey, roleKey,
    SCHEMA, TYPE_COLORS, TIER_FILL, ROLE_COLORS, ROLE_NAMES, NO_ROLE };
})();
