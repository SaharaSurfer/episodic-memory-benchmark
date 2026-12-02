"use strict";

// What the page asks the server for and keeps in its address: a backbone's
// seed and sessions, and a task's seed, levels and backbone draws; and what
// it asks for a saved task. It looks up nothing on the page: the page reads
// its forms and hands their values over, and puts the query into the
// request and the address.
const PageAddress = (() => {
  // The axes of a cell beside its sessions, in grid order.
  const AXES = ["versions", "mode", "lures", "status", "hops"];

  // A seed or a task seed as the server reads it from the address: "007" is
  // 7, and none asked, null, is the server's seed 0. BigInt keeps a long
  // seed whole.
  const readSeed = (asked) => String(BigInt(asked ?? "0"));

  // The backbone draws as the server reads them from the address's draws:
  // "05" is 5, and none asked is 1.
  const readDraws = (asked) => Number(asked ?? "1");

  // A backbone's query: a seed and a level, each left out when blank so the
  // server picks its default.
  function scenarioQuery(seed, level) {
    const q = new URLSearchParams();
    if (seed !== "") q.set("seed", seed);
    if (level !== "") q.set("num_sessions", level);
    return q;
  }

  // A task's query: the backbone's seed and sessions, the task seed, each
  // axis's level, read from levelOf, and the backbone draws, each left out
  // when blank so the server picks its default, the draws at 1 too. Draws
  // that are no number are kept, for the server to refuse.
  function taskQuery({ seed, level, taskSeed, levelOf, draws }) {
    const q = scenarioQuery(seed, level);
    if (taskSeed !== "") q.set("task_seed", taskSeed);
    for (const axis of AXES) {
      const chosen = levelOf(axis);
      if (chosen) q.set(axis, chosen);
    }
    if (draws !== "" && readDraws(draws) !== 1) q.set("draws", draws);
    return q;
  }

  // The query for the challenge on screen, rebuilt on this backbone: its
  // task seed, levels and draws.
  const challengeOn = (seed, level, { taskSeed, cell, draws }) =>
    taskQuery({ seed, level, taskSeed, draws: String(draws),
      levelOf: (axis) => String(cell[axis]) });

  // The address of what is on screen: its backbone, and its task's settings
  // while a challenge is on screen.
  function addressOf(drawn) {
    const seed = String(drawn.meta.seed);
    const level = String(drawn.meta.num_sessions);
    return drawn.cell === null ? scenarioQuery(seed, level) :
      challengeOn(seed, level, drawn);
  }

  // A saved task's query: its batch directory, its cell's sessions and
  // levels, and its index.
  function savedQuery(dir, cell, index) {
    const q = new URLSearchParams({ dir, num_sessions: cell.num_sessions });
    for (const axis of AXES) q.set(axis, cell[axis]);
    q.set("index", index);
    return q;
  }

  return { AXES, readSeed, readDraws, scenarioQuery, taskQuery, challengeOn,
    addressOf, savedQuery };
})();
