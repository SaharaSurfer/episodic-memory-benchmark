"use strict";

const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const VIEWER = path.join(__dirname, "../../../tools/graph_viewer");

// Run one of the viewer's scripts in the page's context, as the page loads
// it. A top-level const stays out of the context's globals, so the one the
// script defines, if named, is handed over; a library names none.
function runScript(page, file, name) {
  const source = fs.readFileSync(path.join(VIEWER, file), "utf8");
  vm.runInContext(name ? `${source}\nglobalThis.${name} = ${name};` : source,
    page);
}

// A page of its own holding one script that needs no library.
function loadScript(file, name) {
  const page = vm.createContext({});
  runScript(page, file, name);
  return page;
}

module.exports = { runScript, loadScript };
