import test from "node:test";
import assert from "node:assert/strict";

import { buildTreeSvg, downloadPng, downloadSvg, prepareTreeSvg } from "../static/js/tree-visualization-renderer.js";

function sampleTree() {
  return {
    root: 0,
    nodes: [
      { id: 0, is_leaf: false, feature: "x < score", threshold: 1.25, impurity: 0.5, samples: 4, weighted_samples: 4, left: 1, right: 2 },
      { id: 1, is_leaf: true, impurity: 0, samples: 2, weighted_samples: 2, predicted_class: "no", class_distribution: { no: 2, yes: 0 } },
      { id: 2, is_leaf: true, impurity: 0, samples: 2, weighted_samples: 2, predicted_class: "yes", class_distribution: { no: 0, yes: 2 } },
    ],
  };
}

function completeTree(depth) {
  const nodes = [];
  let nextId = 0;
  const addSubtree = (remainingDepth) => {
    const id = nextId++;
    if (remainingDepth === 0) {
      nodes.push({
        id,
        is_leaf: true,
        impurity: 0,
        samples: 1,
        weighted_samples: 1,
        predicted_class: "long classification label",
        class_distribution: { "long classification label": 1 },
      });
      return id;
    }
    const node = {
      id,
      is_leaf: false,
      feature: "feature_name_that_is_long_enough_to_test_export_bounds",
      threshold: remainingDepth,
      impurity: 0.5,
      samples: 2 ** remainingDepth,
      weighted_samples: 2 ** remainingDepth,
    };
    nodes.push(node);
    node.left = addSubtree(remainingDepth - 1);
    node.right = addSubtree(remainingDepth - 1);
    return id;
  };
  return { root: addSubtree(depth), nodes };
}

function fakeBrowser({ imageLoads = true, canvasAvailable = true, pngAvailable = true } = {}) {
  const downloads = [];
  const revoked = [];
  const links = [];
  const canvases = [];
  const images = [];
  const operations = [];
  const environment = {
    Blob,
    URL: {
      createObjectURL(blob) { const url = `blob:${downloads.length + 1}`; downloads.push({ blob, url }); return url; },
      revokeObjectURL(url) { revoked.push(url); },
    },
    setTimeout(callback) { callback(); },
    Image: class {
      naturalWidth = 640;
      naturalHeight = 480;
      constructor() { images.push(this); }
      set src(value) {
        this.source = value;
        queueMicrotask(() => imageLoads ? this.onload() : this.onerror());
      }
      decode() {
        operations.push("image-decode");
        return Promise.resolve();
      }
    },
    document: {
      fonts: { ready: Promise.resolve() },
      body: { appendChild(link) { link.attached = true; } },
      createElement(tag) {
        if (tag === "a") {
          const link = { click() { this.clicked = true; }, remove() { this.removed = true; } };
          links.push(link);
          return link;
        }
        if (tag === "canvas") {
          const context = {
            fillStyle: "",
            fillRect(...args) { operations.push({ type: "fillRect", fillStyle: this.fillStyle, args }); },
            drawImage(...args) { operations.push({ type: "drawImage", args: args.slice(1) }); },
          };
          const canvas = {
            width: 0,
            height: 0,
            getContext() { return canvasAvailable ? context : null; },
            toBlob(callback, type) { callback(pngAvailable ? new Blob(["png"], { type }) : null); },
          };
          canvases.push(canvas);
          return canvas;
        }
        throw new Error(`Unexpected element ${tag}`);
      },
    },
  };
  return { environment, downloads, revoked, links, canvases, images, operations };
}

test("tree SVG includes split rules, node metrics, class distributions, and escaped text", () => {
  const svg = buildTreeSvg(sampleTree(), { task: "classification", criterion: "gini" });

  assert.match(svg, /x &lt; score ≤ 1\.25/);
  assert.match(svg, /gini: 0\.5/);
  assert.match(svg, /Samples: 4/);
  assert.match(svg, /Predict: no/);
  assert.match(svg, /no: 2 · yes: 0/);
  assert.match(svg, /<path class="tree-edge"/);
});

test("regression SVG presents leaf predictions", () => {
  const tree = { root: 0, nodes: [{ id: 0, is_leaf: true, impurity: 0.25, samples: 3, weighted_samples: 3, predicted_value: 2.75 }] };
  const svg = buildTreeSvg(tree, { task: "regression", criterion: "squared_error" });
  assert.match(svg, /Predict: 2\.75/);
  assert.match(svg, /squared_error: 0\.25/);
});

test("standalone SVG exports include styles, namespace, white background, and the complete tree viewBox", async () => {
  const { environment, downloads } = fakeBrowser();
  const svg = buildTreeSvg(sampleTree(), { task: "classification", criterion: "gini" });
  const zoomedSvg = svg.replace('viewBox="0 0 540 384"', 'viewBox="200 80 50 40"');

  downloadSvg(zoomedSvg, "tree.svg", environment);
  const exportedSvg = downloads[0].blob;

  const markup = await exportedSvg.text();
  assert.equal(exportedSvg.type, "image/svg+xml;charset=utf-8");
  assert.match(markup, /xmlns="http:\/\/www\.w3\.org\/2000\/svg"/);
  assert.match(markup, /width="540" height="384" viewBox="0 0 540 384"/);
  assert.match(markup, /<style>[\s\S]*\.tree-edge[\s\S]*\.node-title[\s\S]*<\/style>/);
  assert.match(markup, /\.tree-export-background\s*\{\s*fill:\s*#fff/);
  assert.ok(markup.indexOf("tree-export-background") < markup.indexOf('<path class="tree-edge"'));
  assert.match(markup, /stroke: #475569/);
  assert.match(markup, /fill: #123226/);
  assert.match(markup, /font-size: 13px/);
  assert.match(markup, /x &lt; score/);
  assert.match(prepareTreeSvg(svg), /Predict: yes/);

  const measured = prepareTreeSvg({
    outerHTML: svg,
    getBBox() { return { x: -20, y: 10, width: 600, height: 400 }; },
  });
  assert.match(measured, /width="624" height="424" viewBox="-32 -2 624 424"/);
  assert.match(measured, /class="tree-export-background" x="-32" y="-2"/);
});

test("PNG export waits for fonts and rasterizes the full styled SVG on a white 3x canvas", async () => {
  const { environment, downloads, revoked, links, canvases, images, operations } = fakeBrowser();
  const svg = buildTreeSvg(sampleTree(), { task: "classification", criterion: "gini" });
  let releaseFonts;
  environment.document.fonts.ready = new Promise((resolve) => { releaseFonts = resolve; });

  const exportPromise = downloadPng(svg, "tree.png", environment);
  await Promise.resolve();
  assert.equal(images.length, 0, "image decoding must wait for fonts");
  releaseFonts();
  await exportPromise;

  const rasterizedSvg = await downloads[0].blob.text();
  assert.equal(downloads[0].blob.type, "image/svg+xml;charset=utf-8");
  assert.match(rasterizedSvg, /<style>/);
  assert.match(rasterizedSvg, /class="tree-export-background"/);
  assert.equal(downloads[1].blob.type, "image/png");
  assert.deepEqual([canvases[0].width, canvases[0].height], [1620, 1152]);
  assert.equal(operations[0], "image-decode");
  assert.deepEqual(operations[1], {
    type: "fillRect",
    fillStyle: "#fff",
    args: [0, 0, 1620, 1152],
  });
  assert.deepEqual(operations[2], { type: "drawImage", args: [0, 0, 1620, 1152] });
  assert.deepEqual(links.map((link) => link.download), ["tree.png"]);
  assert.ok(links[0].clicked && links[0].removed);
  assert.equal(new Set(revoked).size, 2);
  assert.ok(revoked.includes("blob:1"));
  assert.ok(revoked.includes("blob:2"));
});

test("classifier, regressor, and forest-member trees preserve labels for small and large exports", async () => {
  const cases = [
    ["classification", { ...sampleTree().nodes[0], feature: "feature_name_that_is_long & escaped < safely" }, "class label that is also unusually long"],
    ["regression", { id: 0, is_leaf: true, impurity: 0.25, samples: 3, weighted_samples: 3, predicted_value: 2.75 }, null],
    ["classification", { ...sampleTree().nodes[0], feature: "forest_member_feature" }, "forest class"],
  ];

  for (const [task, root, label] of cases) {
    const tree = task === "regression"
      ? { root: 0, nodes: [root] }
      : sampleTree();
    if (task !== "regression") {
      tree.nodes[0] = root;
      tree.nodes[1].predicted_class = label;
    }
    const svg = prepareTreeSvg(buildTreeSvg(tree, { task, criterion: "gini" }));
    assert.match(svg, /<style>/);
    assert.match(svg, task === "regression" ? /Predict: 2\.75/ : /Predict: /);
    if (task !== "regression") assert.match(svg, /feature_name_that_is_long|forest_member_feature/);
  }

  const largeTree = completeTree(4);
  const largeSvg = prepareTreeSvg(buildTreeSvg(largeTree, { task: "classification", criterion: "gini" }));
  assert.match(largeSvg, /width="4320" height="900" viewBox="0 0 4320 900"/);
  assert.equal((largeSvg.match(/class="tree-node/g) || []).length, 31);
  assert.equal((largeSvg.match(/class="tree-edge"/g) || []).length, 30);
  assert.match(largeSvg, /long classification label/);
  assert.match(largeSvg, /feature_name_that_is_long_enough_to_test_export_bounds/);

  const cappedTree = buildTreeSvg(completeTree(6), { task: "classification", criterion: "gini" });
  const { environment, canvases } = fakeBrowser();
  await downloadPng(cappedTree, "large-tree.png", environment);
  assert.equal(canvases[0].width, 32767);
  assert.ok(canvases[0].height < 32767);
  assert.ok(canvases[0].width * canvases[0].height <= 100_000_000);
});

test("PNG export reports image and canvas failures instead of downloading a blank file", async () => {
  const svg = buildTreeSvg(sampleTree(), { task: "classification", criterion: "gini" });
  const failedImage = fakeBrowser({ imageLoads: false });
  await assert.rejects(downloadPng(svg, "tree.png", failedImage.environment), /could not be rendered as an image/);
  assert.equal(failedImage.links.length, 0);

  const failedCanvas = fakeBrowser({ canvasAvailable: false });
  await assert.rejects(downloadPng(svg, "tree.png", failedCanvas.environment), /canvas could not be created/);
  assert.equal(failedCanvas.links.length, 0);

  const failedEncoding = fakeBrowser({ pngAvailable: false });
  await assert.rejects(downloadPng(svg, "tree.png", failedEncoding.environment), /could not encode the tree as PNG/);
  assert.equal(failedEncoding.links.length, 0);
});
