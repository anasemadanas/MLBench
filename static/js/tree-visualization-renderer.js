function escapeXml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&apos;");
}

function formatNumber(value, digits = 4) {
  const number = Number(value);
  return Number.isFinite(number) ? Number(number.toFixed(digits)).toString() : "—";
}

function treeLayout(tree) {
  const nodes = Array.isArray(tree?.nodes) ? tree.nodes : [];
  const byId = new Map(nodes.map((node) => [Number(node.id), node]));
  const root = Number(tree?.root ?? 0);
  if (!byId.has(root)) throw new Error("The saved tree has no valid root node.");
  const positions = new Map();
  const stack = [{ id: root, depth: 0, expanded: false }];
  let leafCount = 0;
  let maxDepth = 0;

  while (stack.length) {
    const item = stack.pop();
    const node = byId.get(item.id);
    if (!node) throw new Error(`The saved tree refers to missing node ${item.id}.`);
    maxDepth = Math.max(maxDepth, item.depth);
    if (node.is_leaf) {
      positions.set(item.id, { x: 110 + leafCount * 270, y: 58 + item.depth * 172, depth: item.depth });
      leafCount += 1;
    } else if (item.expanded) {
      const left = positions.get(Number(node.left));
      const right = positions.get(Number(node.right));
      if (!left || !right) throw new Error(`The saved tree has invalid children for node ${item.id}.`);
      positions.set(item.id, { x: (left.x + right.x) / 2, y: 58 + item.depth * 172, depth: item.depth });
    } else {
      stack.push({ ...item, expanded: true });
      stack.push({ id: Number(node.right), depth: item.depth + 1, expanded: false });
      stack.push({ id: Number(node.left), depth: item.depth + 1, expanded: false });
    }
  }

  return {
    nodes,
    byId,
    positions,
    width: Math.max(320, leafCount * 270),
    height: Math.max(190, (maxDepth + 1) * 172 + 40),
  };
}

function nodeMarkup(node, position, metadata) {
  const width = 228;
  const height = 136;
  const top = position.y;
  const left = position.x - width / 2;
  const task = metadata.task;
  const criterion = metadata.criterion || "criterion";
  const split = node.is_leaf
    ? `Predict: ${task === "classification" ? node.predicted_class : formatNumber(node.predicted_value)}`
    : `${node.feature} ≤ ${formatNumber(node.threshold)}`;
  const secondary = [
    `${criterion}: ${formatNumber(node.impurity)}`,
    `Samples: ${node.samples}`,
    node.is_leaf ? `Weighted samples: ${formatNumber(node.weighted_samples, 2)}` : "Left: true · Right: false",
  ];
  const classEntries = Object.entries(node.class_distribution || {});
  const distribution = task === "classification"
    ? classEntries.slice(0, 3).map(([label, count]) => `${label}: ${formatNumber(count, 2)}`).join(" · ")
    : "";
  const allText = [split, ...secondary, distribution].filter(Boolean).join(" | ");
  const textMarkup = [
    `<text class="node-title" x="${position.x}" y="${top + 25}" text-anchor="middle">${escapeXml(split)}</text>`,
    ...secondary.map((text, index) =>
      `<text class="node-secondary" x="${position.x}" y="${top + 51 + index * 18}" text-anchor="middle">${escapeXml(text)}</text>`
    ),
    ...(distribution ? [`<text class="node-class-summary" x="${position.x}" y="${top + 117}" text-anchor="middle">${escapeXml(distribution)}</text>`] : []),
  ].join("");
  return `<g class="tree-node${node.is_leaf ? " is-leaf" : ""}" data-node-id="${Number(node.id)}" role="button" tabindex="0" aria-label="${escapeXml(allText)}"><title>${escapeXml(allText)}</title><rect x="${left}" y="${top}" width="${width}" height="${height}"></rect>${textMarkup}</g>`;
}

const TREE_EXPORT_STYLES = `
.tree-export-background { fill: #fff; }
.tree-edge { fill: none; stroke: #475569; stroke-width: 2; }
.tree-node rect { fill: #10233a; stroke: #0284c7; stroke-width: 2; rx: 12; }
.tree-node.is-leaf rect { fill: #123226; stroke: #22c55e; }
.tree-node.is-selected rect { stroke: #fbbf24; stroke-width: 4; }
.tree-node text { fill: #e2e8f0; font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-size: 13px; }
.tree-node .node-title { fill: #fff; font-weight: 700; }
.tree-node .node-secondary { fill: #cbd5e1; font-size: 12px; }
.tree-node .node-class-summary { fill: #7dd3fc; font-size: 11px; }
`;

export function buildTreeSvg(tree, metadata = {}) {
  const layout = treeLayout(tree);
  const edges = [];
  for (const node of layout.nodes) {
    if (node.is_leaf) continue;
    const parent = layout.positions.get(Number(node.id));
    for (const childId of [node.left, node.right]) {
      const child = layout.positions.get(Number(childId));
      edges.push(`<path class="tree-edge" d="M ${parent.x} ${parent.y + 136} V ${child.y - 20} H ${child.x} V ${child.y}"></path>`);
    }
  }
  const nodeElements = layout.nodes.map((node) =>
    nodeMarkup(node, layout.positions.get(Number(node.id)), metadata)
  ).join("");
  return `<svg xmlns="http://www.w3.org/2000/svg" class="tree-canvas" width="${layout.width}" height="${layout.height}" viewBox="0 0 ${layout.width} ${layout.height}" preserveAspectRatio="xMinYMin meet" role="img" aria-label="Fitted decision tree">${edges.join("")}${nodeElements}</svg>`;
}

function getSvgAttribute(tag, name) {
  const match = tag.match(new RegExp(`\\s${name}\\s*=\\s*(["'])(.*?)\\1`));
  return match?.[2] ?? null;
}

function setSvgAttribute(tag, name, value) {
  const pattern = new RegExp(`\\s${name}\\s*=\\s*(["'])(.*?)\\1`);
  if (pattern.test(tag)) return tag.replace(pattern, ` ${name}="${value}"`);
  return tag.replace(/>$/, ` ${name}="${value}">`);
}

function parseSvgDimension(value) {
  if (!value || value.endsWith("%")) return 0;
  const dimension = Number.parseFloat(value);
  return Number.isFinite(dimension) && dimension > 0 ? dimension : 0;
}

function getSvgContentBounds(svgElement) {
  if (typeof svgElement?.getBBox !== "function") return null;
  const bounds = svgElement.getBBox();
  if (![bounds.x, bounds.y, bounds.width, bounds.height].every(Number.isFinite)
    || bounds.width <= 0
    || bounds.height <= 0) {
    throw new Error("The rendered tree content could not be measured for export.");
  }
  return bounds;
}

function createExportSvg(svgMarkup) {
  const source = typeof svgMarkup === "string" ? svgMarkup : svgMarkup?.outerHTML;
  const rootMatch = typeof source === "string" ? source.match(/<svg\b[^>]*>/i) : null;
  if (!rootMatch) throw new Error("The rendered tree SVG is unavailable for export.");

  const originalRoot = rootMatch[0];
  const viewBox = (getSvgAttribute(originalRoot, "viewBox") || "").trim().split(/[\s,]+/).map(Number);
  const bounds = getSvgContentBounds(svgMarkup);
  let x = 0;
  let y = 0;
  let width = Math.ceil(parseSvgDimension(getSvgAttribute(originalRoot, "width")) || viewBox[2] || 0);
  let height = Math.ceil(parseSvgDimension(getSvgAttribute(originalRoot, "height")) || viewBox[3] || 0);
  if (!width || !height) throw new Error("The rendered tree SVG has invalid dimensions.");
  if (bounds) {
    const padding = 12;
    x = Math.floor(bounds.x - padding);
    y = Math.floor(bounds.y - padding);
    width = Math.ceil(bounds.x + bounds.width + padding) - x;
    height = Math.ceil(bounds.y + bounds.height + padding) - y;
  }

  let root = originalRoot;
  root = setSvgAttribute(root, "xmlns", "http://www.w3.org/2000/svg");
  root = setSvgAttribute(root, "width", String(width));
  root = setSvgAttribute(root, "height", String(height));
  root = setSvgAttribute(root, "viewBox", `${x} ${y} ${width} ${height}`);

  const background = `<rect class="tree-export-background" x="${x}" y="${y}" width="${width}" height="${height}"></rect>`;
  const content = `<style>${TREE_EXPORT_STYLES}</style>${background}`;
  return {
    markup: source.replace(originalRoot, `${root}${content}`),
    width,
    height,
  };
}

export function prepareTreeSvg(svgMarkup) {
  return createExportSvg(svgMarkup).markup;
}

function triggerDownload(blob, filename, environment) {
  if (!blob || blob.size === 0) throw new Error("The generated tree image is empty.");
  const url = environment.URL.createObjectURL(blob);
  const link = environment.document.createElement("a");
  link.href = url;
  link.download = filename;
  link.hidden = true;
  environment.document.body.appendChild(link);
  link.click();
  link.remove();
  environment.setTimeout(() => environment.URL.revokeObjectURL(url), 0);
}

export function downloadSvg(svgMarkup, filename, environment = globalThis) {
  const markup = prepareTreeSvg(svgMarkup);
  triggerDownload(new environment.Blob([markup], { type: "image/svg+xml;charset=utf-8" }), filename, environment);
}

export async function downloadPng(svgMarkup, filename, environment = globalThis) {
  const { markup, width, height } = createExportSvg(svgMarkup);
  if (environment.document.fonts?.ready) await environment.document.fonts.ready;
  const svgUrl = environment.URL.createObjectURL(new environment.Blob([markup], { type: "image/svg+xml;charset=utf-8" }));
  try {
    const image = new environment.Image();
    image.decoding = "async";
    await new Promise((resolve, reject) => {
      image.onload = resolve;
      image.onerror = () => reject(new Error("The tree SVG could not be rendered as an image."));
      image.src = svgUrl;
    });
    if (typeof image.decode === "function") await image.decode();
    if (!image.naturalWidth || !image.naturalHeight) {
      throw new Error("The tree SVG rendered with invalid image dimensions.");
    }

    const canvas = environment.document.createElement("canvas");
    const scale = Math.min(
      3,
      32767 / width,
      32767 / height,
      Math.sqrt(100_000_000 / (width * height))
    );
    canvas.width = Math.max(1, Math.ceil(width * scale));
    canvas.height = Math.max(1, Math.ceil(height * scale));
    const context = canvas.getContext("2d");
    if (!context) throw new Error("PNG export is unavailable because a canvas could not be created.");
    context.fillStyle = "#fff";
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.drawImage(image, 0, 0, canvas.width, canvas.height);
    const png = await new Promise((resolve, reject) => {
      canvas.toBlob((blob) => blob ? resolve(blob) : reject(new Error("The browser could not encode the tree as PNG.")), "image/png");
    });
    if (!png.size) throw new Error("The browser generated an empty PNG for this tree.");
    triggerDownload(png, filename, environment);
  } finally {
    environment.URL.revokeObjectURL(svgUrl);
  }
}

export function calculateTreeLayout(tree) {
  const { width, height, positions } = treeLayout(tree);
  return { width, height, positions };
}
