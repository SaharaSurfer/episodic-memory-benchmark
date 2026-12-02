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

// A page of its own holding one script that needs no library, with any of
// the browser's globals it uses beside the language's own.
function loadScript(file, name, globals = {}) {
  const page = vm.createContext({ ...globals });
  runScript(page, file, name);
  return page;
}

// A value a script made, copied into this context as plain JSON: its
// objects fail a strict compare with ours, which have other prototypes.
const plain = (value) => JSON.parse(JSON.stringify(value));

module.exports = { runScript, loadScript, plain };
