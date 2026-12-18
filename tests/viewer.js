// node --max-old-space-size=256 tests/viewer.js
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const zlib = require("node:zlib");
const readline = require("node:readline");
const root = path.join(__dirname, "../rnago");
const html = fs.readFileSync(path.join(root, "viewer/index.html"), "utf8");
const script = html.split("<script>")[1].split("</script>")[0];
const CHECK_ATTRS = new Set(["d", "x", "y", "x1", "y1", "x2", "y2", "cx", "cy", "r", "width", "height"]);

function createEnv(embeddedRecord = null) {
  let doc;
  class Element {
    constructor(tag) { this.tag = tag; this.children = []; this.style = {}; this.attrs = {}; this.listeners = {}; this.parent = null; }
    set innerHTML(value) { this.children = value ? [new Element("h3"), new Element("div"), new Element("p")] : []; }
    appendChild(child) { if (child && typeof child === "object") child.parent = this; this.children.push(child); }
    contains(node) { return node === this || this.children.some(c => c && c.contains && c.contains(node)); }
    querySelectorAll(tag) { return this.children.filter(c => c.tag === tag); }
    addEventListener(name, fn) { (this.listeners[name] ||= []).push(fn); this["on" + name] = e => this.dispatch(name, e); }
    dispatch(name, event = {}) {
      if (!event.target) event = { ...event, target: this };
      for (const fn of this.listeners[name] || []) fn(event);
      if (this.parent && (name === "mouseover" || name === "mouseout" || name === "click" || name === "focusin" || name === "focusout")) {
        this.parent.dispatch(name, event);
      }
    }
    getAttribute(k) { return this.attrs[k]; }
    focus() {
      const prev = doc.activeElement;
      doc.activeElement = this;
      if (prev && prev !== this) prev.dispatch("focusout", { target: prev, relatedTarget: this });
      this.dispatch("focusin", { target: this });
    }
    blur() {
      if (doc.activeElement === this) {
        doc.activeElement = null;
        this.dispatch("focusout", { target: this, relatedTarget: null });
      }
    }
    setAttribute(k, v) {
      if (typeof v === "number") assert(Number.isFinite(v), `non-finite ${k}=${v}`);
      if (CHECK_ATTRS.has(k)) assert(!/NaN|Infinity|undefined/.test(String(v)), `bad ${k}=${v}`);
      this.attrs[k] = v;
    }
  }
  const ids = Object.fromEntries([...html.matchAll(/id="([^"]+)"/g)].map(m => [m[1], new Element()]));
  if (embeddedRecord !== null) ids.prediction = { textContent: JSON.stringify(embeddedRecord) };
  doc = {
    activeElement: null,
    title: "rnago",
    getElementById: id => ids[id],
    createElement: tag => new Element(tag),
    createElementNS: (_, tag) => new Element(tag),
    createTextNode: text => text,
  };
  const win = { location: { protocol: "http:" } };
  new Function("document", "window", script)(doc, win);
  return { ids, document: doc, window: win, submit: () => ids.form.onsubmit({ preventDefault() {} }) };
}

// Build one lookup response at a time from the bundled six-column table.
function record([entry, sequence, raw, method, resolution, released]) {
  const pairs = raw.split(";").filter(Boolean).map(p => p.split("-").map(Number));
  pairs.sort(([a, b], [c, d]) => a - c || b - d);
  const used = new Set();
  const shown = pairs.filter(([a, b]) => {
    if (used.has(a) || used.has(b)) return false;
    used.add(a).add(b);
    return true;
  });
  const rec = {
    id: entry, sequence, length: sequence.length, tier: "K", pairs, consensus_pairs: [],
    known_structure: { entry, method, resolution, released }, pseudoknot_pairs: crossings(pairs),
  };
  if (shown.length !== pairs.length) rec.display_pairs = shown;
  return rec;
}

function crossings(sorted) {
  const hit = new Set();
  for (let i = 0; i < sorted.length; ++i) {
    const [a, b] = sorted[i];
    for (let j = i + 1; j < sorted.length && sorted[j][0] < b; ++j) {
      if (sorted[j][0] !== a && sorted[j][1] > b) hit.add(sorted[i]).add(sorted[j]);
    }
  }
  return [...hit];
}

async function check(env, rec) {
  const { ids, window, submit } = env;
  ids.sequence.value = rec.sequence;
  window.pywebview = { api: { predict(...args) {
    assert.deepEqual(args, [rec.sequence, false, true]);
    return rec;
  } } };
  submit();
  await new Promise(setImmediate);
  assert.equal(ids.result.hidden, false, ids.status.textContent);
  assert.equal(ids.views.children.length, 2);
  for (const arcs of [false, true]) {
    const button = ids.views.children[+arcs];
    if (!button.className) button.onclick();
    const svg = ids.drawing.children[0];
    const nodes = svg.children.filter(n => n.attrs.tabindex !== undefined);
    assert.equal(nodes.length, rec.length);
    assert.equal(nodes.filter(n => n.attrs.tabindex === "0").length, 1);
    const paths = svg.querySelectorAll("path");
    if (arcs) {
      assert.equal(paths.length, rec.pairs.length);
      const crossing = new Set(rec.pseudoknot_pairs.map(String));
      for (const p of paths) {
        const [, a, b] = p.attrs["aria-label"].match(/^Positions (\d+) and (\d+)/);
        assert.equal(p.attrs.stroke === "#C1440E", crossing.has(a + "," + b));
      }
    } else {
      const shown = rec.display_pairs || rec.pairs;
      const nCross = crossings(shown).length;
      const overlayPaths = paths.length - 1;
      assert.equal(svg.querySelectorAll("line").length + overlayPaths, shown.length);
      if (nCross > 0) assert(overlayPaths >= 1 && overlayPaths < nCross);
      else assert.equal(overlayPaths, 0);
    }
    if (rec.display_pairs) {
      const all = {};
      for (const [a, b] of rec.pairs) {
        (all[a] ||= []).push(b);
        (all[b] ||= []).push(a);
      }
      for (const [i, partners] of Object.entries(all)) {
        if (partners.length < 2) continue;
        nodes[i - 1].dispatch("mouseover");
        assert(ids["pair-detail"].textContent.includes(partners.join(", ")));
      }
    }
    svg.dispatch("keydown", { key: "End", preventDefault() {} });
    assert.equal(nodes.at(-1).attrs.tabindex, "0");
  }
}

async function defaultView(env, rec) {
  env.window.pywebview = { api: { predict: async () => rec } };
  env.ids.sequence.value = rec.sequence;
  env.submit();
  await new Promise(setImmediate);
  return env.ids.views.children.findIndex(button => button.className === "on");   // 0: structure, 1: arcs
}

async function main() {
  // 1. Embedded HTML export runs in its own isolated DOM so it never interferes with desktop tests.
  const hairpin = {
    ...record(["sample <1>", "GGGAAAACCC", "1-10;2-9;3-8"]),
    structure: "(((....)))", tier: "N", models: ["RibonanzaNet-SS", "RNAformer"],
    warnings: [], version: "1.6.0", seconds: 0,
  };
  const embeddedEnv = createEnv(hairpin);
  assert(embeddedEnv.ids.request.hidden);
  assert(embeddedEnv.ids.summary.textContent.includes("sample <1>"));
  assert(embeddedEnv.ids["version-note"].textContent.includes("1.6.0"));
  assert.equal(embeddedEnv.ids["dot-bracket"].textContent, hairpin.structure);
  assert.match(embeddedEnv.ids["pair-detail"].textContent, /Hover or click/);
  const bases = embeddedEnv.ids.drawing.children[0].querySelectorAll("text");
  for (let i = 0; i < 5; ++i) {
    assert(Math.abs(Number(bases[i].attrs.x) + Number(bases[9 - i].attrs.x) - 960) < 0.2);
    assert(Math.abs(Number(bases[i].attrs.y) - Number(bases[9 - i].attrs.y)) < 0.2);
  }

  // 2. Desktop app tests over all 2,309 bundled experimental structures.
  const env = createEnv();
  const { ids, document, window, submit } = env;
  ids.family.checked = false;
  ids.lookup.checked = true;
  const input = fs.createReadStream(path.join(root, "data/known_structures.csv.gz")).pipe(zlib.createGunzip());
  let total = 0, multi = 0;
  for await (const line of readline.createInterface({ input })) {
    if (line.startsWith("entry,")) continue;
    const rec = record(line.split(","));
    await check(env, rec);
    total++;
    if (rec.display_pairs) multi++;
  }

  // 3. Default view selection, duplicate warning filtering, error handling, and input validation.
  const knot = {
    ...record(["knot <2>", "AAUUUCUACUAAUUGUAGAUGCCGCTACCCCGA", "2-10;2-13;3-8;5-19;6-18;7-17;7-18;9-15"]),
    warnings: ["Structure and dot-bracket omit 2 of 8 pairs that share a nucleotide. Arcs and pair list include every pair."],
  };
  assert.equal(knot.display_pairs.length, 6);
  assert.equal(await defaultView(env, knot), 1);
  assert.match(ids.subset.textContent, /many pairs cross/);
  assert(ids["warning-box"].hidden);
  assert.equal(await defaultView(env, record(["plain", hairpin.sequence, "1-10;2-9;3-8"])), 0);
  const longPlain = { ...hairpin, sequence: "A".repeat(601), length: 601, structure: ".".repeat(601), pairs: [], pseudoknot_pairs: [] };
  assert.equal(await defaultView(env, longPlain), 1);
  assert.equal(ids.drawing.children[0].children.filter(n => n.attrs.tabindex !== undefined).length, 601);

  ids.lookup.checked = false;
  window.pywebview.api.predict = (_, family, lookup) => {
    assert.equal(lookup, false);
    return Promise.reject(new Error("failed request"));
  };
  submit();
  await new Promise(setImmediate);
  assert(ids.result.hidden);
  assert.equal(ids.status.textContent, "failed request");
  assert.equal(ids.status.getAttribute("role"), "alert");

  ids.sequence.value = "😀";
  submit();
  assert(ids.result.hidden);
  assert.match(ids.status.textContent, /😀/);
  for (const tricky of ["AAAAAAAAAA\u212A", "AAAAAAAAAA\u017F"]) {
    ids.sequence.value = tricky;
    submit();
    assert(ids.result.hidden);
    assert.match(ids.status.textContent, /nucleotide letters only/);
  }
  ids.sequence.value = "!";
  submit();
  assert(ids.result.hidden);
  assert.match(ids.status.textContent, /nucleotide letters only/);

  // 4. Tier F with family consensus & warnings, 0-pair sequence in both views, deeply nested 10,000-nt RNA.
  const famRec = {
    id: "fam1", sequence: "GGGAAAACCC", length: 10, structure: "(((....)))", tier: "F",
    pairs: [[1, 10], [2, 9], [3, 8]], pseudoknot_pairs: [], consensus_pairs: [[1, 10]],
    family: { name: "Example", accession: "RF00001", evalue: 1e-25, strand: "+", qcov: 0.95, blend_weight: 0.6 },
    models: ["RibonanzaNet-SS", "RNAformer"], windows: null,
    warnings: ["example warning"], version: "1.6.0",
  };
  assert.equal(await defaultView(env, famRec), 0);
  assert.equal(ids["warning-box"].hidden, false);
  assert.equal(ids.warnings.children[0].textContent, "example warning");
  assert(ids.cards.children.some(c => c.children[0].textContent === "Rfam family"));
  assert(!ids.cards.children.some(c => /confidence/i.test(c.children[0].textContent)));
  assert(ids.legend.children.length >= 2);
  ids.views.children[1].onclick();
  assert(ids.drawing.children[0].querySelectorAll("path").some(p => p.attrs["aria-label"].includes("family consensus")));

  const unpaired = {
    id: "u10", sequence: "AAAAAAAAAA", length: 10, structure: "..........",
    tier: "N", pairs: [], pseudoknot_pairs: [], consensus_pairs: [],
    models: ["RibonanzaNet-SS", "RNAformer"], windows: null, family: null,
    warnings: [], version: "1.6.0",
  };
  assert.equal(await defaultView(env, unpaired), 0);
  ids.views.children[1].onclick();
  assert.equal(ids.drawing.children[0].querySelectorAll("path").length, 0);

  const deepPairs = [];
  for (let s = 0; s < 2495; ++s) deepPairs.push([2 * s + 1, 10000 - 2 * s]);
  const deep10k = {
    id: "deep10k", sequence: "G".repeat(5000) + "C".repeat(5000), length: 10000,
    structure: ".".repeat(10000), tier: "L", pairs: deepPairs, pseudoknot_pairs: [], consensus_pairs: [],
    models: ["RibonanzaNet-SS", "RNAstructure", "RNAformer"], windows: { length: 512, stride: 256, count: 39 },
    family: null, warnings: [], version: "1.6.0",
  };
  assert.equal(await defaultView(env, deep10k), 1);
  ids.views.children[0].onclick();
  assert.equal(ids.drawing.children[0].querySelectorAll("line").length, deepPairs.length);

  // 5. CR-only FASTA parsing, nt counter, Cmd/Ctrl+Enter shortcut, result kept on edit, validation.
  let seenSeq = null;
  window.pywebview = { api: { predict: async s => { seenSeq = s; return { ...unpaired }; } } };
  ids.sequence.value = ">cr_only extra description\rAAAAAAAAAA";
  ids.sequence.dispatch("input");
  assert.equal(ids.count.textContent, "10 nt");
  ids.sequence.dispatch("keydown", { key: "Enter", metaKey: true, preventDefault() {} });
  await new Promise(setImmediate);
  assert.equal(seenSeq, "AAAAAAAAAA");
  assert(ids.summary.textContent.includes("cr_only") && !ids.summary.textContent.includes("extra description"));
  ids.sequence.value = "A";
  ids.sequence.dispatch("input");
  assert.equal(ids.count.textContent, "1 nt");
  assert.equal(ids.result.hidden, false);  // typing preserves previous result
  ids.sequence.value = "ACGU";
  submit();
  assert.match(ids.status.textContent, /at least 10/);
  ids.sequence.value = ">a\nAAAAAAAAAA\n>b\nCCCCCCCCCC";
  submit();
  assert.equal(ids.status.textContent, "Enter one sequence only.");

  // 6. Delegated hover, keyboard navigation (ArrowRight/ArrowLeft/Home/End), SVG background no-op, focus persistence.
  await defaultView(env, hairpin);
  const svg = ids.drawing.children[0];
  const nodes = svg.children.filter(n => n.attrs.tabindex !== undefined);
  svg.dispatch("mouseover", { target: svg });
  svg.dispatch("click", { target: svg });
  assert.match(ids["pair-detail"].textContent, /Hover or click/);
  nodes[0].focus();
  assert(ids["pair-detail"].textContent.includes("Position 1 (G) pairs with 10"));
  svg.dispatch("keydown", { key: "ArrowRight", altKey: true, preventDefault() {} });
  svg.dispatch("keydown", { key: "ArrowRight", shiftKey: true, preventDefault() {} });
  assert.equal(nodes[0].attrs.tabindex, "0");  // modifier combos ignored
  svg.dispatch("keydown", { key: "ArrowRight", preventDefault() {} });
  assert.equal(nodes[1].attrs.tabindex, "0");
  svg.dispatch("keydown", { key: "ArrowLeft", preventDefault() {} });
  assert.equal(nodes[0].attrs.tabindex, "0");
  svg.dispatch("keydown", { key: "End", preventDefault() {} });
  assert.equal(nodes.at(-1).attrs.tabindex, "0");
  svg.dispatch("keydown", { key: "Home", preventDefault() {} });
  assert.equal(nodes[0].attrs.tabindex, "0");
  nodes[1].dispatch("mouseover");
  nodes[1].dispatch("mouseout");
  assert(ids["pair-detail"].textContent.includes("Position 1 (G) pairs with 10"));

  // Arc click pins pair and blurs focused base; background click unpins.
  ids.views.children[1].onclick();
  const arcSvg = ids.drawing.children[0];
  const arcNodes = arcSvg.children.filter(n => n.attrs.tabindex !== undefined);
  const arcPaths = arcSvg.querySelectorAll("path");
  arcNodes[0].focus();
  arcPaths[1].dispatch("click");
  assert.equal(document.activeElement, null);
  arcPaths[1].dispatch("mouseout");
  assert(ids["pair-detail"].textContent.includes("2") && ids["pair-detail"].textContent.includes("9"));
  arcSvg.dispatch("click", { target: arcSvg });
  assert.match(ids["pair-detail"].textContent, /Hover or click/);

  // Consensus swatch matches rendered overlay status (blue solid when promoted, orange dashed when overlay).
  const crossCons = {
    id: "cc", sequence: "GGGGAAAACCCCAAAAGGGGCCCC", length: 24, structure: "((((.[..))))........]...",
    tier: "F", pairs: [[1, 12], [2, 11], [3, 10], [4, 9], [6, 21]],
    pseudoknot_pairs: [[1, 12], [2, 11], [3, 10], [4, 9], [6, 21]],
    consensus_pairs: [[1, 12]], family: famRec.family, models: famRec.models,
    windows: null, warnings: [], version: "1.6.0",
  };
  await defaultView(env, crossCons);
  ids.views.children[0].onclick();
  const swatch = ids.legend.children.at(-1).children[0];
  assert.equal(swatch.style.borderColor, "#0072B2");
  assert.equal(swatch.style.borderTopStyle, undefined);
  const overlayCons = { ...crossCons, consensus_pairs: [[6, 21]] };
  await defaultView(env, overlayCons);
  ids.views.children[0].onclick();
  const oSwatch = ids.legend.children.at(-1).children[0];
  assert.equal(oSwatch.style.borderColor, "#C1440E");
  assert.equal(oSwatch.style.borderTopStyle, "dashed");

  // Malformed pairs (self-pair, reversed, duplicate, out-of-range) do not crash layout or Arcs.
  const messy = {
    id: "messy", sequence: "GGGAAAACCC", length: 10, structure: "(((....)))",
    tier: "N", pairs: [[10, 1], [1, 10], [5, 5], [0, 5], [1, 99], [2, 9]],
    pseudoknot_pairs: null, consensus_pairs: [], models: [], windows: null,
    family: { name: "X", accession: null, evalue: null, qcov: null, blend_weight: null },
    warnings: [], version: "1.6.0",
  };
  await defaultView(env, messy);
  ids.views.children[1].onclick();
  assert.equal(ids.drawing.children[0].querySelectorAll("path").length, 2);

  // 7. Native pywebview clipboard bridge, stale-copy race guard, async browser clipboard, and execCommand fallback.
  await defaultView(env, hairpin);
  let resolveSlowCopy;
  window.pywebview = { api: { predict: async () => unpaired, copy: () => new Promise(r => { resolveSlowCopy = r; }) } };
  const slowCopy = ids.copy.onclick();
  await defaultView(env, unpaired);  // switch record while copy is in flight
  resolveSlowCopy(true);
  await slowCopy;
  assert.equal(ids["copy-status"].textContent, "");  // stale copy must not flash on new record

  await defaultView(env, hairpin);
  let copiedText = null;
  window.pywebview = { api: { predict: async () => hairpin, copy: async t => { copiedText = t; return true; } } };
  await ids.copy.onclick();
  assert.equal(copiedText, hairpin.structure);
  assert.equal(ids["copy-status"].textContent, "Copied.");

  // Browser / exported HTML path (no pywebview.api.copy): async clipboard, then fallback.
  copiedText = null;
  window.pywebview = null;
  const origNav = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  try {
    Object.defineProperty(globalThis, "navigator", {
      configurable: true,
      value: { clipboard: { writeText: async t => { copiedText = t; } } },
    });
    await ids.copy.onclick();
    assert.equal(copiedText, hairpin.structure);
    assert.equal(ids["copy-status"].textContent, "Copied.");
    Object.defineProperty(globalThis, "navigator", { configurable: true, value: {} });
    let execCalled = false;
    document.execCommand = () => { execCalled = true; return true; };
    window.getSelection = null;
    await ids.copy.onclick();
    assert.equal(execCalled, false);
    assert.match(ids["copy-status"].textContent, /Copy from the box below/);
    document.execCommand = () => { throw new Error("blocked"); };
    window.getSelection = () => ({ selectAllChildren() {}, removeAllRanges() {} });
    await ids.copy.onclick();
    assert.match(ids["copy-status"].textContent, /Ctrl\+C/);
    document.execCommand = () => true;
    await ids.copy.onclick();
    assert.equal(ids["copy-status"].textContent, "Copied.");
  } finally {
    if (origNav) Object.defineProperty(globalThis, "navigator", origNav);
  }

  assert.equal(total, 2309);
  assert(multi > 0);
  console.log(`${total} records, ${multi} with multiple partners`);
}
main().catch(e => { console.error(e); process.exitCode = 1; });
