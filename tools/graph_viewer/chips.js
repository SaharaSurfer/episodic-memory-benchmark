"use strict";

// What the top bar's chips say of the export on screen and of the batch
// listed, the seed a die draws, and which popover is open. It looks up
// nothing on the page and touches no live graph: the page shows the text and
// hands over its chips, its popovers and its fetch.
const TopChips = (() => {
  // Each axis of a cell in grid order, and how the chip writes its level.
  const LEVEL_TEXT = [
    ["versions", (n) => `v${n}`],
    ["mode", (m) => m],
    ["lures", (n) => `L${n}`],
    ["status", (s) => s],
    ["hops", (n) => `h${n}`],
  ];

  // Between a chip's build settings and its axes, as the popover groups them.
  const SEPARATOR = " │ ";

  // The backbone chip's text: the pack and the seed, then the sessions.
  const backboneText = (meta) =>
    `${meta.pack} · seed ${meta.seed}${SEPARATOR}${meta.num_sessions} sessions`;

  // The challenge chip's text: the task seed, and the draws if above 1, then
  // the cell's levels; "none" with no challenge on screen.
  function challengeText(taskSeed, cell, draws) {
    if (cell === null) return "none";
    const settings = [`task ${taskSeed}`,
      ...(draws > 1 ? [`${draws} draws`] : [])];
    const axes = LEVEL_TEXT.map(([axis, text]) => text(cell[axis]));
    return settings.join(" · ") + SEPARATOR + axes.join(" · ");
  }

  // The route that lists a batch directory's tasks.
  const TASKS = "/tasks";
  // The axes of a cell in the order its directory's name joins them.
  const CELL_AXES = ["num_sessions", ...LEVEL_TEXT.map(([axis]) => axis)];

  // A saved task as the batch names it: its cell's directory, then its
  // index.
  const cellName = (cell) => CELL_AXES.map((axis) => cell[axis]).join("-");
  const taskName = (cell, index) => `${cellName(cell)}/${index}`;

  const count = (n, noun) => `${n} ${noun}${n === 1 ? "" : "s"}`;

  // What the batch chip and popover show with no batch listed, or a refusal.
  const nothingListed = (note, error) =>
    ({ chip: "none", note, error, groups: [] });

  // The list route's answer as the batch popover shows it: a note under the
  // path field, the tasks by cell, each unfilled one marked, and the chip's
  // text, the directory's last name and its tasks.
  function batchShown(path, { batch_seed: seed, complete, tasks }) {
    const groups = [];
    for (const { cell, index, filled } of tasks) {
      const name = cellName(cell);
      if (groups.at(-1)?.name !== name) groups.push({ name, tasks: [] });
      const title = `task ${taskName(cell, index)}` +
        (filled ? "" : ": unfilled, no backbone took it");
      groups.at(-1).tasks.push({ cell, index, filled, title });
    }
    const unfilled = tasks.filter(({ filled }) => !filled).length;
    const held = complete ? count(tasks.length, "task") :
      `incomplete: ${count(tasks.length, "task")} written so far`;
    const note = `batch seed ${seed} · ${held}` +
      (unfilled ? `, ${unfilled} unfilled` : "");
    const last = path.split("/").filter(Boolean).at(-1) ?? path;
    const chip = [last, count(tasks.length, "task"),
      ...(complete ? [] : ["incomplete"])].join(" · ");
    return { chip, note, error: false, groups };
  }

  // Ask the server for the batch at the path, as typed, and say what the
  // batch popover shows: the batch, or the server's refusal under the field.
  // An empty path asks for nothing.
  async function listBatch(path, fetch) {
    if (path.trim() === "") return nothingListed("", false);
    try {
      const r = await fetch(`${TASKS}?dir=${encodeURIComponent(path)}`);
      if (!r.ok) {
        return nothingListed((await r.text()).trim() || r.statusText, true);
      }
      return batchShown(path, await r.json());
    } catch (err) {
      return nothingListed(err.message, true);
    }
  }

  // A seed a die draws.
  const freshSeed = () => String(Math.floor(Math.random() * 1000000));

  // The chips' popovers, each given as its chip and its popover: at most one
  // is open. discarded runs each time they close without Load or Build, so
  // the page can put its forms back to what is on screen.
  function popovers(pairs, discarded) {
    // Close every popover, its form keeping what it says.
    function close() {
      for (const { chip, pop } of pairs) {
        pop.hidden = true;
        chip.setAttribute("aria-expanded", "false");
      }
    }

    function discard() {
      close();
      discarded();
    }

    // A chip opens its popover, with the focus in its first field, or closes
    // it if open; the other closes.
    function toggle(chip) {
      const { pop } = pairs.find((pair) => pair.chip === chip);
      const opening = pop.hidden;
      discard();
      pop.hidden = !opening;
      chip.setAttribute("aria-expanded", String(opening));
      if (opening) pop.querySelector("input").focus();
    }

    // Esc closes the open popover and hands the focus back to its chip.
    // Whether one was open: with none, Esc is the page's.
    function escape() {
      const open = pairs.find(({ pop }) => !pop.hidden);
      if (!open) return false;
      discard();
      open.chip.focus();
      return true;
    }

    return { close, discard, toggle, escape };
  }

  return { SEPARATOR, backboneText, challengeText, freshSeed, popovers,
    taskName, listBatch };
})();
