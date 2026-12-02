"use strict";

// What the top bar's two chips say of the export on screen, the seed a die
// draws, and which popover is open. It looks up nothing on the page and
// touches no live graph: the page shows the text and hands over its chips
// and popovers.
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

  return { SEPARATOR, backboneText, challengeText, freshSeed, popovers };
})();
