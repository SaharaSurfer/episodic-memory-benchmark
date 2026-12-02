"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const { loadScript } = require("./load.js");

// The picture script alone, as the page loads it: it needs no library.
const { GraphPicture } = loadScript("picture.js", "GraphPicture");

// Three sessions. Session 1 creates a and the terminal b, a's name and
// phone, b's number and a link from a to b. Session 2 creates c and its
// first name, gives the older a a new name, re-says b's number and links c
// to a. Session 3 creates nothing, gives c a new name and re-says a's new
// name and c's old one.
const value = (id, entity, relation, session,
  { saidIn = [], latest = false } = {}) => ({ id, entity, relation,
  value: id.toUpperCase(), session, said_in: saidIn, latest });
const D = {
  sessions: [{ index: 1, tier_name: "short" },
    { index: 2, tier_name: "long" }, { index: 3, tier_name: "medium" }],
  entity_types: [{ name: "person", relations: ["name", "phone"] },
    { name: "card", relations: ["number"] }],
  entities: [{ id: "a", type: "person", session: 1, terminal: false },
    { id: "b", type: "card", session: 1, terminal: true },
    { id: "c", type: "person", session: 2, terminal: false }],
  values: [
    value("a1", "a", "name", 1),
    value("a2", "a", "name", 2, { saidIn: [3], latest: true }),
    value("ap1", "a", "phone", 1, { latest: true }),
    value("b1", "b", "number", 1, { saidIn: [2], latest: true }),
    value("c1", "c", "name", 2, { saidIn: [3] }),
    value("c2", "c", "name", 3, { latest: true }),
  ],
  links: [{ source: "a", target: "b", relation: "holds", session: 1 },
    { source: "c", target: "a", relation: "knows", session: 2 }],
};

const picture = GraphPicture.of(D);
// The script's objects fail a strict compare with ours, so each is copied
// into this realm first; a set of ids becomes a sorted array.
const plain = (x) => JSON.parse(JSON.stringify(x));
const sorted = (ids) => [...ids].sort();
const edgesOf = (cls, of = picture) => of.elements
  .filter((e) => e.group === "edges" && e.classes.split(" ").includes(cls))
  .map((e) => plain({ ...e.data, classes: e.classes }));

test("each record is found by its id, with its kind", () => {
  const kinds = Object.fromEntries(Object.entries(picture.records)
    .map(([id, r]) => [id, r.kind]));

  assert.deepEqual(plain(kinds), {
    a: "entity", b: "entity", c: "entity",
    a1: "value", a2: "value", ap1: "value", b1: "value", c1: "value",
    c2: "value",
    "ses:1": "session", "ses:2": "session", "ses:3": "session",
    "l:a:holds": "link", "l:c:knows": "link",
  });
  assert.equal(picture.records.a2.row, D.values[1]);
});

test("each pair's chain is in order, with an arrow to each later version", () => {
  const ids = (chain) => plain(chain.map((v) => v.id));

  assert.deepEqual(ids(picture.chains.a.name), ["a1", "a2"]);
  assert.deepEqual(ids(picture.chains.a.phone), ["ap1"]);
  assert.deepEqual(ids(picture.chains.b.number), ["b1"]);
  assert.deepEqual(ids(picture.chains.c.name), ["c1", "c2"]);
  // None from a's name to its phone, which follows it in the export.
  assert.deepEqual(edgesOf("chain").map((e) => [e.source, e.target]),
    [["a1", "a2"], ["c1", "c2"]]);
});

test("each node carries its classes, and its colour or its label and fill", () => {
  const nodes = Object.fromEntries(picture.elements
    .filter((e) => e.group === "nodes")
    .map((e) => [e.data.id, plain({ classes: e.classes, ...e.data })]));
  // A colour per type, in the order the pack declares the types.
  const [person, card] = GraphPicture.TYPE_COLORS;
  const { short, long, medium } = GraphPicture.TIER_FILL;
  const node = (id, classes, data) => ({ classes, id, ...data });

  assert.deepEqual(nodes, {
    a: node("a", "entity", { color: person }),
    b: node("b", "entity terminal", { color: card }),
    c: node("c", "entity", { color: person }),
    a1: node("a1", "value", { color: person }),
    a2: node("a2", "value latest mentioned", { color: person }),
    ap1: node("ap1", "value latest", { color: person }),
    b1: node("b1", "value latest mentioned", { color: card }),
    c1: node("c1", "value mentioned", { color: person }),
    c2: node("c2", "value latest", { color: person }),
    "ses:1": node("ses:1", "session", { label: "S-01", fill: short }),
    "ses:2": node("ses:2", "session", { label: "S-02", fill: long }),
    "ses:3": node("ses:3", "session", { label: "S-03", fill: medium }),
  });
});

test("a session's block holds what it made and said, and nothing else", () => {
  assert.deepEqual(plain(picture.blocks[2]), {
    entities: ["c"],
    values: ["a2", "c1"],
    mentions: ["b1"],
    links: ["l:c:knows"],
  });
  assert.deepEqual(plain(picture.blocks[3]), {
    entities: [], values: ["c2"], mentions: ["a2", "c1"], links: [],
  });
});

test("a session has an edge to each entity it created or only re-said", () => {
  const edges = edgesOf("touch").map((e) =>
    [e.source, e.target, e.classes].join(" ")).sort();

  // None from session 2 to a, which it only gave a new value, nor from
  // session 3 to c for its new value: those are the values' own edges.
  assert.deepEqual(edges, [
    "ses:1 a touch born", "ses:1 b touch born", "ses:2 b touch said-only",
    "ses:2 c touch born", "ses:3 a touch said-only", "ses:3 c touch said-only",
  ]);
});

// One session that creates x, gives it a value and re-says that value.
const selfSaid = GraphPicture.of({
  sessions: [{ index: 1, tier_name: "short" }],
  entity_types: [{ name: "person", relations: ["name"] }],
  entities: [{ id: "x", type: "person", session: 1, terminal: false }],
  values: [value("x1", "x", "name", 1, { saidIn: [1], latest: true })],
  links: [],
});

test("a session that created an entity and re-said its value is born there", () => {
  assert.deepEqual(edgesOf("touch", selfSaid).map((e) => e.classes),
    ["touch born"]);
});

test("a value that occurred in a session isn't said there too", () => {
  const { ids, saidHere } = selfSaid.selection("ses:1");

  assert.ok(ids.has("r:x1"));
  assert.equal(saidHere.size, 0);
});

test("a session's selection keeps its block and how it reaches it", () => {
  const { ids, saidHere } = picture.selection("ses:2");

  assert.deepEqual(sorted(ids), sorted([
    "ses:2",
    // The entity it created and the one it re-said a value of.
    "t:2:c", "c", "t:2:b", "b",
    // Their values that are in the block.
    "r:c1", "c1", "r:b1", "b1",
    // A new value of an entity it has no edge to, by the value's own edge.
    "oc:a2", "a2",
    // Not the link it created out of c.
  ]));
  assert.deepEqual(sorted(saidHere), ["r:b1"]);
});

test("a session's selection keeps its block, and says here exactly its mentions", () => {
  const { ids, saidHere } = picture.selection("ses:3");

  assert.deepEqual(sorted(ids), sorted([
    "ses:3", "t:3:a", "a", "t:3:c", "c",
    "r:a2", "a2", "r:c1", "c1", "r:c2", "c2",
  ]));
  assert.deepEqual(sorted(saidHere), ["r:a2", "r:c1"]);
});

test("an entity's selection is it, its edges and their far ends", () => {
  const { ids, saidHere } = picture.selection("b");

  assert.deepEqual(sorted(ids), sorted([
    "b", "r:b1", "b1", "l:a:holds", "a", "t:1:b", "ses:1", "t:2:b", "ses:2",
  ]));
  assert.equal(saidHere.size, 0);
});

test("a value's selection is it, its edges and their far ends", () => {
  const { ids, saidHere } = picture.selection("a2");

  assert.deepEqual(sorted(ids), sorted([
    "a2", "r:a2", "a", "oc:a2", "ses:2", "sd:a2:3", "ses:3", "ch:a2", "a1",
  ]));
  assert.equal(saidHere.size, 0);
});

test("a type's selection keeps its entities, their values and the edges " +
  "among them", () => {
  const { ids, saidHere } = picture.selection(GraphPicture.typeKey("person"));

  assert.deepEqual(sorted(ids), sorted([
    "a", "c", "a1", "a2", "ap1", "c1", "c2",
    "r:a1", "r:a2", "r:ap1", "r:c1", "r:c2", "ch:a2", "ch:c2",
    // A link between two of the type's entities, not one out to a card.
    "l:c:knows",
    // No session, so no session edge.
  ]));
  assert.equal(saidHere.size, 0);
});

test("each entity type is counted by its entities", () => {
  assert.deepEqual(plain(picture.typeCounts), { person: 2, card: 1 });
  // A type with no entity is counted too, at none.
  const empty = GraphPicture.of({ ...D, entities: [], values: [], links: [] });
  assert.deepEqual(plain(empty.typeCounts), { person: 0, card: 0 });
});

test("a session reaches an entity it made, or only mentioned", () => {
  const reach = Object.fromEntries(picture.sessions.map((s) =>
    [s.id, Object.fromEntries(s.reach.map((r) => [r.entity, r.how]))]));

  // Session 3 gave c a new value and re-said an old one: made wins.
  assert.deepEqual(plain(reach), {
    "ses:1": { a: "made", b: "made" },
    "ses:2": { c: "made", a: "made", b: "mentioned" },
    "ses:3": { c: "made", a: "mentioned" },
  });
});

test("the elements form a graph: unique ids, every edge between two nodes", () => {
  const ids = picture.elements.map((e) => e.data.id);
  const nodes = new Set(picture.elements
    .filter((e) => e.group === "nodes").map((e) => e.data.id));
  const edges = picture.elements.filter((e) => e.group === "edges");

  assert.equal(new Set(ids).size, ids.length);
  for (const e of edges) {
    assert.ok(nodes.has(e.data.source), e.data.id);
    assert.ok(nodes.has(e.data.target), e.data.id);
  }
  assert.equal(nodes.size,
    D.entities.length + D.values.length + D.sessions.length);
});

test("each entity's links out and in", () => {
  const ends = (links) => plain(links.map((l) => l.source + ">" + l.target));

  assert.deepEqual(ends(picture.linksOut.a), ["a>b"]);
  assert.deepEqual(ends(picture.linksIn.a), ["c>a"]);
  assert.deepEqual(ends(picture.linksOut.b), []);
  assert.deepEqual(ends(picture.linksIn.b), ["a>b"]);
});

test("an export of the schema the page reads has no fault", () => {
  assert.equal(GraphPicture.schemaFault({ schema: GraphPicture.SCHEMA }),
    null);
});

test("an export of another schema, or of none, is refused with a message",
  () => {
    const old = GraphPicture.schemaFault({ schema: "graph-viewer-export/1" });

    assert.match(old, /graph-viewer-export\/1/);
    assert.ok(old.includes(GraphPicture.SCHEMA), old);
    assert.match(GraphPicture.schemaFault({}), /no schema/);
  });

test("a seed too large for a number is read as its digits, exactly", () => {
  // A redrawn backbone's seed is forked to 64 bits; a number holds 53.
  const read = GraphPicture.parseExport(
    '{"meta": {"seed": 16916323779412271114, "num_sessions": 8}}');

  assert.equal(read.meta.seed, "16916323779412271114");
  assert.equal(read.meta.num_sessions, 8);
});

test("a saved task's seeds too large for a number are read as digits", () => {
  const read = GraphPicture.parseExport('{"metadata": {"index": 3, ' +
    '"task_seed": 9007199254740993, "ended_on_scenario_seed": ' +
    '16916323779412271114, "batch_seed": 7}}');

  assert.equal(read.metadata.task_seed, "9007199254740993");
  assert.equal(read.metadata.ended_on_scenario_seed, "16916323779412271114");
  assert.equal(read.metadata.batch_seed, 7);
  assert.equal(read.metadata.index, 3);
});

test("a seed a number holds is read as the number", () => {
  assert.equal(GraphPicture.parseExport('{"meta": {"seed": 7}}').meta.seed,
    7);
});

// D as a challenge's export. The named entity a is also the holder, at hops
// 0; b is a lure's path end. Construction injected the lure c, with its
// values and its link to a, and a decoy update a2 of the base entity a.
// A node's row of the export's roles.
const role = (roles, origin = "base") => ({ roles, origin });
const challenged = GraphPicture.of({ ...D, roles: {
  a: role(["named", "holder"]), b: role(["path"]),
  c: role(["lure"], "delta"),
  a1: role([]), a2: role(["decoy"], "delta"), ap1: role([]), b1: role([]),
  c1: role([], "delta"), c2: role([], "delta"),
} });
// Each entity's and value's data, by id.
const nodeData = (of) => Object.fromEntries(of.elements
  .filter((e) => e.group === "nodes" && !e.classes.includes("session"))
  .map((e) => [e.data.id, plain(e.data)]));

// Each mark node of a picture, by id: its classes and data.
const markNodes = (of) => Object.fromEntries(of.elements
  .filter((e) => e.group === "nodes" && /^(bdg|dot):/.test(e.data.id))
  .map((e) => [e.data.id, plain({ classes: e.classes, ...e.data })]));

// A picture's records, by id, copied into this realm.
const byId = (rows) => Object.fromEntries(plain(rows).map((r) => [r.id, r]));
// A picture's elements other than its marks.
const unmarked = (of) => plain(of.elements
  .filter((e) => !/^(bdg|dot):/.test(e.data.id)));

test("the layout is handed every mark, each badge's size, and every " +
  "node's width", () => {
  const { entity, value, mentioned } = GraphPicture.NODE_SIZE;

  // A badge is 11 tall, and wider only for a second letter.
  assert.deepEqual(byId(challenged.marks.badges), byId([
    { id: "bdg:a", of: "a", w: 16, h: 11, strong: true },
    { id: "bdg:b", of: "b", w: 11, h: 11, strong: false },
    { id: "bdg:c", of: "c", w: 11, h: 11, strong: false },
    { id: "bdg:a2", of: "a2", w: 11, h: 11, strong: false }]));
  assert.deepEqual(byId(challenged.marks.dots), byId([
    { id: "dot:c", of: "c" }, { id: "dot:a2", of: "a2" },
    { id: "dot:c1", of: "c1" }, { id: "dot:c2", of: "c2" }]));
  assert.deepEqual(plain(challenged.sizes), { a: entity, b: entity,
    c: entity, a1: value, a2: mentioned, ap1: value, b1: mentioned,
    c1: mentioned, c2: value });
});

test("each badge is drawn as a node with its node's letters, solid for N " +
  "or H", () => {
  const letters = { a: "NH", b: "P", c: "L", a2: "D" };
  const badges = Object.fromEntries(Object.entries(markNodes(challenged))
    .filter(([id]) => id.startsWith("bdg:")));

  // None on a node with no role, injected or not.
  assert.deepEqual(badges, Object.fromEntries(plain(challenged.marks.badges)
    .map((b) => [b.id, { classes: b.strong ? "badge strong" : "badge", ...b,
      text: letters[b.of] }])));
});

test("every injected node is drawn a dot, sized to its node, and none " +
  "smaller than 3 units", () => {
  const dots = Object.values(markNodes(challenged))
    .filter((m) => m.classes === "dot");
  const sizes = Object.fromEntries(dots.map((m) =>
    [m.of, Math.round(m.size * 100) / 100]));

  // A third of an entity's 22; nearly half a value's 7, or 9 re-said.
  assert.deepEqual(sizes, { c: 7.48, a2: 4.05, c1: 4.05, c2: 3.15 });
  assert.ok(dots.every((m) => m.size >= 3));
});

test("a lookalike's badge says K", () => {
  const lookalike = GraphPicture.of({ ...D, roles: { a: role(["named",
    "holder"]), b: role(["lookalike"], "delta") } });

  assert.deepEqual(plain(markNodes(lookalike)["bdg:b"]), { classes: "badge",
    id: "bdg:b", of: "b", w: 11, h: 11, strong: false, text: "K" });
  // The challenge above has none to count.
  assert.equal(lookalike.roleCounts.lookalike, 1);
});

test("each challenge role has a letter of its own and a name for the key",
  () => {
    const letters = Object.values(GraphPicture.ROLE_LETTERS);

    assert.deepEqual(Object.keys(GraphPicture.ROLE_LETTERS),
      plain(GraphPicture.ROLES));
    assert.deepEqual(Object.keys(GraphPicture.ROLE_NAMES),
      plain(GraphPicture.ROLES));
    assert.equal(new Set(letters).size, letters.length);
    assert.ok(letters.every((l) => /^[A-Z]$/.test(l)));
  });

test("a challenge's roles are counted, a node once in each role it holds", () => {
  assert.deepEqual(plain(challenged.roleCounts), {
    named: 1, holder: 1, path: 1, lure: 1, lookalike: 0, decoy: 1,
  });
});

test("a challenge role's selection keeps the nodes holding it, and " +
  "no edge", () => {
  const selected = (r) => challenged.selection(GraphPicture.roleKey(r));
  const kept = (r) => sorted(selected(r).ids);

  assert.deepEqual(kept("named"), ["a"]);
  assert.deepEqual(kept("holder"), ["a"]);
  assert.deepEqual(kept("path"), ["b"]);
  assert.deepEqual(kept("lure"), ["c"]);
  assert.deepEqual(kept("decoy"), ["a2"]);
  assert.deepEqual(kept("lookalike"), []);
  assert.equal(selected("lure").saidHere.size, 0);
});

test("a key names a node, or else a type or a challenge role", () => {
  const keys = ["a", "a2", "ses:1", "l:a:holds", GraphPicture.typeKey("person"),
    GraphPicture.roleKey("lure"), null];

  assert.deepEqual(Object.fromEntries(keys.map((k) =>
    [String(k), picture.isNode(k)])), {
    a: true, a2: true, "ses:1": true, "l:a:holds": true,
    "type:person": false, "role:lure": false, null: false,
  });
});

test("a key of no kind keeps nothing", () => {
  const { ids, saidHere } = picture.selection("nothing:x");

  assert.equal(ids.size, 0);
  assert.equal(saidHere.size, 0);
});

test("injected nodes are counted, and none on a backbone", () => {
  assert.equal(challenged.injectedCount, 4);
  assert.equal(picture.injectedCount, 0);
});

test("a node's roles and origin are found by its id; none for a base node " +
  "with no role, nor on a backbone", () => {
  assert.deepEqual(plain(challenged.roleOf("a")),
    { roles: ["named", "holder"], injected: false });
  assert.deepEqual(plain(challenged.roleOf("a2")),
    { roles: ["decoy"], injected: true });
  assert.deepEqual(plain(challenged.roleOf("c1")),
    { roles: [], injected: true });
  assert.equal(challenged.roleOf("a1"), null);
  assert.equal(picture.roleOf("a"), null);
});

test("a scenario with no roles has no badge and no dot", () => {
  assert.deepEqual(markNodes(picture), {});
  assert.deepEqual(plain(GraphPicture.of({ ...D, roles: {} }).elements),
    plain(picture.elements));
  assert.deepEqual(plain(picture.marks), { badges: [], dots: [] });
});

// The challenge row of an answerable cell at hops 0 that asks a's name at
// its second version, under latest, unless told otherwise.
const challengeRow = (over = {}) => ({
  cell: { versions: 2, mode: "latest", lures: 1, status: "answerable",
    hops: 0 },
  selector: "person (name A2) · name", cue: null, oracle_sessions: [],
  named: "a", holder: "a", gold: ["a2"], absence: null, ...over,
});
// A challenge's picture, from D with its roles and this row.
const challengeOf = (row) =>
  GraphPicture.of({ ...challenged.scenario, challenge: row }).challenge;

test("the challenge panel names the cell's five levels in the grid's order",
  () => {
    const panel = plain(challengeOf(challengeRow()));

    assert.deepEqual(panel.levels, [["versions", 2], ["mode", "latest"],
      ["lures", 1], ["status", "answerable"], ["hops", 0]]);
    assert.equal(panel.selector, "person (name A2) · name");
  });

test("the challenge panel says latest where there is no cue, else the cue",
  () => {
    assert.equal(challengeOf(challengeRow()).cue, "latest");
    assert.equal(challengeOf(challengeRow({ cue: "exact: 2024-11-06" })).cue,
      "exact: 2024-11-06");
  });

test("the challenge panel gives N and H by id, one entity at hops 0", () => {
  const panel = plain(challengeOf(challengeRow({ holder: "b" })));

  assert.equal(panel.named, "a");
  assert.equal(panel.holder, "b");
  assert.equal(plain(challengeOf(challengeRow())).holder, "a");
});

test("the challenge panel's gold is each value node with its value", () => {
  const one = plain(challengeOf(challengeRow()));
  const two = plain(challengeOf(challengeRow({
    cell: { ...challengeRow().cell, status: "conflicting" },
    named: "c", holder: "c", gold: ["c1", "c2"] })));

  assert.deepEqual(one.gold, [{ id: "a2", value: "A2", session: 2 }]);
  // Under conflicting, both values.
  assert.deepEqual(two.gold, [{ id: "c1", value: "C1", session: 2 },
    { id: "c2", value: "C2", session: 3 }]);
  assert.equal(two.absence, null);
});

test("under absent the panel names no N, H or gold, and gives the false " +
  "anchor and the source lure", () => {
  const panel = plain(challengeOf(challengeRow({
    cell: { ...challengeRow().cell, status: "absent" },
    named: null, holder: null, gold: [],
    absence: { source_lure: "c", false_anchor: "name C3",
      edited_part: "name" } })));

  assert.equal(panel.named, null);
  assert.equal(panel.holder, null);
  assert.deepEqual(panel.gold, []);
  assert.deepEqual(panel.absence,
    { sourceLure: "c", falseAnchor: "name C3", editedPart: "name" });
});

test("with no challenge there is no challenge panel", () => {
  assert.equal(picture.challenge, null);
  assert.equal(GraphPicture.of({ ...D, challenge: null }).challenge, null);
  // Roles alone are not a challenge's row.
  assert.equal(challenged.challenge, null);
});

// The ids of the edges on the answer trail of a challenge with this row.
const trailOf = (row) => sorted(GraphPicture.of({ ...challenged.scenario,
  challenge: row }).elements.filter((e) =>
  e.classes.split(" ").includes("trail")).map((e) => e.data.id));

test("at hops 0 the trail runs from N, which is H, to its gold value", () => {
  assert.deepEqual(trailOf(challengeRow()), ["r:a2"]);
});

test("at hops 1 the trail runs along the link from N to H, then to gold",
  () => {
    const row = challengeRow({ cell: { ...challengeRow().cell, hops: 1 },
      named: "c", holder: "a" });

    // Not a's link to b, though b holds a challenge role: b is a lure's
    // path end, off the answer's way.
    assert.deepEqual(trailOf(row), ["l:c:knows", "r:a2"]);
  });

test("at hops 1 the trail takes the link against its arrow too", () => {
  const row = challengeRow({ cell: { ...challengeRow().cell, hops: 1 },
    named: "a", holder: "c", gold: ["c2"] });

  assert.deepEqual(trailOf(row), ["l:c:knows", "r:c2"]);
});

test("a dated question's trail runs to its gold, a stale value or not",
  () => {
    const row = challengeRow({ cue: "exact: 2024-11-01", gold: ["a1"] });

    assert.deepEqual(trailOf(row), ["r:a1"]);
  });

test("under conflicting the trail runs from H to each of its two gold " +
  "values", () => {
  const row = challengeRow({ cell: { ...challengeRow().cell,
    status: "conflicting" }, named: "c", holder: "c", gold: ["c1", "c2"] });

  assert.deepEqual(trailOf(row), ["r:c1", "r:c2"]);
});

test("under absent, and on a backbone, there is no gold and no trail", () => {
  const absent = challengeRow({ cell: { ...challengeRow().cell,
    status: "absent" }, named: null, holder: null, gold: [],
    absence: { source_lure: "c", false_anchor: "name C3",
      edited_part: "name" } });

  assert.deepEqual(trailOf(absent), []);
  assert.deepEqual(trailOf(null), []);
});

test("a type's or a challenge role's selection keeps the gold values lit, " +
  "and a node's doesn't", () => {
  const of = GraphPicture.of({ ...challenged.scenario,
    challenge: challengeRow() });
  const kept = (key) => of.selection(key).ids.has("a2");

  assert.ok(kept(GraphPicture.typeKey("card")));
  assert.ok(kept(GraphPicture.roleKey("lure")));
  assert.ok(!kept("b"));
});

// The same three sessions, dated, with sessions 1 and 3 in the oracle
// session set.
const dates = { 1: "2024-11-01", 2: "2024-11-06", 3: "2024-12-02" };
const dated = GraphPicture.of({ ...challenged.scenario,
  sessions: D.sessions.map((s) => ({ ...s, date: dates[s.index] })),
  challenge: { ...challengeRow(), oracle_sessions: [1, 3] } });
// Each session node's data and classes, by id.
const sessionNodes = (of) => Object.fromEntries(of.elements
  .filter((e) => e.group === "nodes" && e.classes.includes("session"))
  .map((e) => [e.data.id, plain({ classes: e.classes, label: e.data.label })]));

test("a session of the oracle session set is marked, and no other", () => {
  assert.deepEqual(sessionNodes(dated), {
    "ses:1": { classes: "session oracle", label: "S-01" },
    "ses:2": { classes: "session", label: "S-02" },
    "ses:3": { classes: "session oracle", label: "S-03" },
  });
  assert.deepEqual([1, 2, 3].map(dated.isOracle), [true, false, true]);
  assert.equal(dated.hasOracle, true);
  assert.equal(dated.oracleCount, 2);
});

test("a session's name carries its date where the export has one", () => {
  assert.deepEqual([1, 2, 3].map(dated.sessionName),
    ["S-01 · 2024-11-01", "S-02 · 2024-11-06", "S-03 · 2024-12-02"]);
});

test("an undated export keeps the bare label and marks no oracle session",
  () => {
    // A backbone's export: every date null, no challenge.
    const backbone = GraphPicture.of({ ...D, challenge: null,
      sessions: D.sessions.map((s) => ({ ...s, date: null })) });

    for (const of of [picture, backbone]) {
      assert.deepEqual([1, 2, 3].map(of.sessionName), ["S-01", "S-02", "S-03"]);
      assert.deepEqual(plain(Object.values(sessionNodes(of))
        .map((n) => n.classes)), ["session", "session", "session"]);
      assert.equal(of.hasOracle, false);
      assert.equal(of.oracleCount, 0);
      assert.equal(of.isOracle(1), false);
    }
    assert.deepEqual(plain(backbone.elements), plain(picture.elements));
  });

test("the canvas's box holds a session's label alone, dated or not", () => {
  for (const of of [picture, dated]) {
    assert.deepEqual(Object.values(sessionNodes(of)).map((n) => n.label),
      ["S-01", "S-02", "S-03"]);
  }
});

test("a session's date is the export's, or null where it has none", () => {
  assert.deepEqual([1, 2, 3].map(dated.sessionDate),
    ["2024-11-01", "2024-11-06", "2024-12-02"]);
  assert.deepEqual([1, 2, 3].map(picture.sessionDate), [null, null, null]);
});

// Two sessions. H's rate is said in session 1, then contested in session 2:
// h2 and h3, neither before the other. The decoy entity d's rate goes the
// same way, d2 and d3 injected by a decoy conflict. The base entity k's
// rate is contested from its first write, so its pair has one place.
const forkValue = (id, entity, session, { version, versions, latest,
  contested = null }) => ({ id, entity, relation: "rate",
  value: id.toUpperCase(), session, said_in: [], version, versions, latest,
  contested });
const stale = { version: 1, versions: 2, latest: false };
const fork = (other) => ({ version: 2, versions: 2, latest: true,
  contested: other });
const firstFork = (other) => ({ version: 1, versions: 1, latest: true,
  contested: other });
const FORKED = {
  sessions: [{ index: 1, tier_name: "short" },
    { index: 2, tier_name: "short" }],
  entity_types: [{ name: "card", relations: ["rate"] }],
  entities: [{ id: "h", type: "card", session: 1 },
    { id: "d", type: "card", session: 1 },
    { id: "k", type: "card", session: 1 }],
  values: [forkValue("h1", "h", 1, stale),
    forkValue("h2", "h", 2, fork("h3")), forkValue("h3", "h", 2, fork("h2")),
    forkValue("d1", "d", 1, stale),
    forkValue("d2", "d", 2, fork("d3")), forkValue("d3", "d", 2, fork("d2")),
    forkValue("k1", "k", 1, firstFork("k2")),
    forkValue("k2", "k", 1, firstFork("k1"))],
  links: [],
  roles: { h: role(["named", "holder"]), d: role(["decoy"], "delta"),
    k: role([]), h1: role([]), h2: role([]), h3: role([]),
    d1: role(["decoy"], "delta"), d2: role(["decoy"], "delta"),
    d3: role(["decoy"], "delta"), k1: role([]), k2: role([]) },
};
const forked = GraphPicture.of(FORKED);
// The chain arrows into the entity's values.
const arrowsInto = (entity) => edgesOf("chain", forked)
  .filter((e) => e.target.startsWith(entity));
const ends = (edges) => edges.map((e) => [e.source, e.target]);

test("a contested pair forks: an arrow from the version before to each " +
  "of its two, none between them", () => {
  assert.deepEqual(ends(arrowsInto("h")), [["h1", "h2"], ["h1", "h3"]]);
});

test("a decoy conflict forks the same way", () => {
  assert.deepEqual(ends(arrowsInto("d")), [["d1", "d2"], ["d1", "d3"]]);
});

test("a decoy entity and each of its values carry their own badge and dot",
  () => {
    const of = (marks) => sorted(marks.map((m) => m.of));
    const decoy = ["d", "d1", "d2", "d3"];

    assert.deepEqual(of(forked.marks.dots), decoy);
    assert.deepEqual(of(forked.marks.badges), [...decoy, "h"]);
  });

test("a challenge's roles change no node or edge of the picture, only add " +
  "its marks", () => {
  // Every node keeps its entity type's colour, and no edge says what was
  // injected: its nodes do.
  assert.deepEqual(unmarked(challenged), plain(picture.elements));
  assert.deepEqual(unmarked(forked), plain(GraphPicture.of({ ...FORKED,
    roles: {} }).elements));
});

test("a pair contested from its first write has no arrow at all", () => {
  assert.deepEqual(ends(arrowsInto("k")), []);
});

test("a chain reads one place after another, a contested pair's two in " +
  "braces at one place", () => {
  const said = (chain) => GraphPicture.chainText(chain, (v) => v.id);

  assert.equal(said(forked.chains.h.rate), "h1 → contested {h2 · h3}");
  assert.equal(said(forked.chains.k.rate), "contested {k1 · k2}");
  assert.equal(said(picture.chains.a.name), "a1 → a2");
});

test("a value stands at its place of how many, or contested with the " +
  "other value", () => {
  const standing = (id) => forked.standing(forked.records[id].row,
    (other) => other.value);

  assert.equal(standing("h1"), "1 of 2 (stale)");
  assert.equal(standing("h2"), "contested with H3");
  assert.equal(standing("h3"), "contested with H2");
  assert.equal(standing("k1"), "contested with K2");
});
