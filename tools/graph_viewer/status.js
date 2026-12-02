"use strict";

// What the status bar says an answer cost: the server's times, read from
// its Server-Timing header, then the drawing's time and untangle's figures.
// And the banner that names a saved task on screen. It touches neither the
// page nor a live graph; the page shows the line and the banner.
const StatusLine = (() => {
  // The server's steps, in the order they run.
  const STEPS = ["backbone", "challenge"];

  // A duration: milliseconds under a second, else seconds.
  const duration = (ms) =>
    ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(2)} s`;

  // The server's times for an answer, from its Server-Timing header: each
  // step's milliseconds by name, and whether the answer was one kept, which
  // gives the times it took when it was made.
  function serverTiming(header) {
    const spent = {};
    let cached = false;
    for (const metric of (header ?? "").split(",")) {
      const [name, ...params] = metric.trim().split(";");
      for (const param of params) {
        const [key, value] = param.split("=");
        if (key === "dur") spent[name] = Number(value);
        if (key === "desc" && value === '"cached"') cached = true;
      }
    }
    return { spent, cached };
  }

  // The line of what a drawn answer cost: the server's times, as
  // `serverTiming` read them, the drawing's milliseconds and untangle's
  // faults before and after.
  function timingLine({ server, drawn, faults }) {
    const cached = server.cached ? " (cached)" : "";
    const steps = STEPS
      .filter((step) => step in server.spent)
      .map((step) => `${step} ${duration(server.spent[step])}${cached}`);
    return [...steps, `drawn ${duration(drawn)}`,
      `untangle ${faults.before - faults.after} fixed / ${faults.after} left`]
      .join(" · ");
  }

  // What the bar says of a task that ended on a backbone redrawn from the
  // one asked.
  const redrawNote = (asked, endedOn) =>
    `backbone redrawn: seed ${asked} → ${endedOn}`;

  // The objects a saved task is compared on, in the order the banner names
  // their fields.
  const COMPARED = ["target_spec", "evaluation_key"];

  // The banner beside the line: with a saved task on screen, its name and
  // whether its rebuild matches what was saved, else each field it differs
  // in, under its object; hidden with none, as after any control's answer,
  // which is a new generation.
  function savedBanner(saved) {
    if (saved === null) return { hidden: true, text: "" };
    const { comparison } = saved;
    const fields = COMPARED.flatMap((object) =>
      comparison[object].map((field) => `${object}.${field}`));
    const said = comparison.matches ? "matches" :
      `differs in ${fields.join(", ")}`;
    return { hidden: false, text: `saved task ${saved.name}: ${said}` };
  }

  // What the bar says of a saved task with no rebuild to draw: the
  // server's line, which says it no longer builds, why it was unfilled or
  // why it is refused, after the task's name.
  const savedRefusal = (name, message) => `saved task ${name}: ${message}`;

  return { serverTiming, timingLine, redrawNote, savedBanner, savedRefusal };
})();
