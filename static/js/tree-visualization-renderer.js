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

function childEntries(node) {
  if (Array.isArray(node?.children)) return node.children.map((item) => typeof item === "object" ? item : { id: item });
  return [node?.left, node?.right].filter((id) => id !== null && id !== undefined).map((id) => ({ id }));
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
      const children = childEntries(node).map((child) => positions.get(Number(child.id)));
      if (!children.length || children.some((child) => !child)) throw new Error(`The saved tree has invalid children for node ${item.id}.`);
      positions.set(item.id, { x: (children[0].x + children[children.length - 1].x) / 2, y: 58 + item.depth * 172, depth: item.depth });
    } else {
      stack.push({ ...item, expanded: true });
      const children = childEntries(node);
      for (let index = children.length - 1; index >= 0; index -= 1) {
        stack.push({ id: Number(children[index].id), depth: item.depth + 1, expanded: false });
      }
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
    : node.categorical ? `Split: ${node.feature}` : `${node.feature} ≤ ${formatNumber(node.threshold)}`;
  const children = childEntries(node);
  const secondary = [
    `${criterion}: ${formatNumber(node.impurity)}`,
    `Samples: ${node.samples}`,
    node.is_leaf ? `Weighted samples: ${formatNumber(node.weighted_samples, 2)}` : node.categorical
      ? `Branches: ${node.omitted_child_count ? `${children.length} shown of ${node.child_count}` : children.length}`
      : "Left: true · Right: false",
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
    for (const entry of childEntries(node)) {
      const child = layout.positions.get(Number(entry.id));
      const midX = (parent.x + child.x) / 2;
      edges.push(`<path class="tree-edge" d="M ${parent.x} ${parent.y + 136} V ${child.y - 20} H ${child.x} V ${child.y}"></path>${entry.branch_value === undefined ? "" : `<text x="${midX}" y="${child.y - 25}" text-anchor="middle" fill="#cbd5e1" font-size="11">${escapeXml(entry.branch_value)}</text>`}`);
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

export function buildSupportVectorHeatmap(inspection, featureNames = []) {
  const vectors = inspection?.support_vectors;
  if (!Array.isArray(vectors) || !vectors.length || vectors.length > 500 ||
      vectors.some((row) => !Array.isArray(row) || row.length > 2_000 || row.some((value) => typeof value !== "number" || !Number.isFinite(value))) ||
      vectors.reduce((size, row) => size + row.length, 0) > 2_000 || !vectors[0]?.length) return null;
  const rows = vectors.slice(0, 40), columns = Math.min(40, rows[0].length);
  const values = rows.flatMap((row) => row.slice(0, columns));
  const low = Math.min(...values), high = Math.max(...values), span = high - low || 1;
  const cellWidth = Math.min(15, 680 / columns), cellHeight = 15;
  const marks = rows.flatMap((row, rowIndex) => row.slice(0, columns).map((value, columnIndex) => {
    const shade = Math.round((value - low) / span * 210);
    const feature = featureNames[columnIndex] ?? `Estimator feature ${columnIndex + 1}`;
    return `<rect x="${70 + columnIndex * cellWidth}" y="${25 + rowIndex * cellHeight}" width="${cellWidth + 0.3}" height="${cellHeight - 1}" fill="rgb(${35 + shade},${85 + Math.round(shade * .45)},${170 - Math.round(shade * .55)})"><title>Support vector ${rowIndex + 1}, ${escapeXml(feature)}: ${value.toPrecision(4)}</title></rect>`;
  })).join("");
  const labels = rows.map((_, index) => `<text x="2" y="${36 + index * cellHeight}" fill="#cbd5e1" font-size="9">SV ${index + 1}</text>`).join("");
  return {
    markup: `<svg viewBox="0 0 760 ${35 + rows.length * cellHeight}" role="img" class="min-w-[600px] max-w-full rounded-lg bg-slate-950 p-2" xmlns="http://www.w3.org/2000/svg">${labels}${marks}</svg>`,
    description: `Bounded heatmap of ${rows.length} support vectors and the first ${columns} estimator-space features. Feature values are not projected; retained fitted data only.`,
  };
}

export function buildCategoricalConditionalHeatmaps(inspection) {
  const features = inspection?.categorical_conditionals;
  if (!Array.isArray(features)) return [];
  const charts = [];
  let remaining = 2_000;
  for (const item of features) {
    const classes = item?.class_order;
    const categories = item?.categories;
    const values = item?.probabilities;
    if (!Array.isArray(classes) || !Array.isArray(categories) || !Array.isArray(values) ||
        !classes.length || !categories.length || values.length !== classes.length ||
        values.some((row) => !Array.isArray(row) || row.length !== categories.length || row.some((v) => !Number.isFinite(v)))) continue;
    const cellCount = classes.length * categories.length;
    if (cellCount > remaining) break;
    remaining -= cellCount;
    const cellW = 26, cellH = 24, left = 100, top = 28;
    const width = Math.max(600, left + categories.length * cellW + 20);
    const height = top + classes.length * cellH + 100;
    const marks = values.flatMap((row, y) => row.map((value, x) => {
      const shade = Math.round(Math.max(0, Math.min(1, value)) * 190);
      return `<rect x="${left + x * cellW}" y="${top + y * cellH}" width="${cellW - 2}" height="${cellH - 2}" fill="rgb(${35 + shade},${85 + Math.round(shade * .45)},${170 - Math.round(shade * .55)})"><title>${escapeXml(classes[y])} given ${escapeXml(item.feature)} = ${escapeXml(categories[x])}: ${Number(value).toFixed(4)}</title></rect>`;
    })).join("");
    const classLabels = classes.map((label, index) => `<text x="${left - 6}" y="${top + index * cellH + 15}" text-anchor="end" fill="#cbd5e1" font-size="10">${escapeXml(label)}</text>`).join("");
    const categoryLabels = categories.map((label, index) => `<text transform="translate(${left + index * cellW + 9} ${top + classes.length * cellH + 8}) rotate(45)" fill="#cbd5e1" font-size="9">${escapeXml(label)}</text>`).join("");
    charts.push({
      title: `Smoothed class likelihood · ${item.feature}`,
      markup: `<svg viewBox="0 0 ${width} ${height}" role="img" class="min-w-[600px] max-w-full rounded-lg bg-slate-950 p-2" xmlns="http://www.w3.org/2000/svg"><text x="${left}" y="16" fill="#94a3b8" font-size="10">Category</text>${classLabels}${categoryLabels}${marks}</svg>`,
      description: `Fitted Laplace-smoothed P(class | ${item.feature} category) for each observed category. This is the custom estimator's retained conditional likelihood table, not a sample prediction.`,
    });
  }
  return charts;
}

export function buildBoostingSummaryChart(summary) {
  const stages = Number(summary?.stage_count), trees = Number(summary?.trees_per_stage);
  if (!Number.isInteger(stages) || stages < 0 || !Number.isInteger(trees) || trees < 1) return null;
  const shown = Math.min(stages, 100), cellW = 6;
  const marks = Array.from({ length: shown }, (_, index) =>
    `<rect x="${36 + index * cellW}" y="58" width="4" height="24" rx="1" fill="#38bdf8"><title>Fitted boosting stage ${index + 1}; ${trees} tree${trees === 1 ? "" : "s"} per stage</title></rect>`).join("");
  const train = Array.isArray(summary.train_score) ? summary.train_score : [];
  const validation = Array.isArray(summary.validation_score) ? summary.validation_score : [];
  const scores = [train, validation].filter((series) => series.length && series.length <= 500 && series.every(Number.isFinite));
  const allScores = scores.flat();
  const low = Math.min(...allScores), high = Math.max(...allScores), span = high - low || 1;
  const scoreLine = (series, color) => series.length < 2 ? "" : `<polyline points="${series.map((value, index) => `${36 + index * (690 / Math.max(1, series.length - 1))},${96 - (value - low) / span * 35}`).join(" ")}" fill="none" stroke="${color}" stroke-width="2"/>`;
  const scoreDescription = scores.length
    ? `${train.length ? `${train.length} training` : ""}${train.length && validation.length ? " and " : ""}${validation.length ? `${validation.length} validation` : ""} score values shown below the stage sequence.`
    : "No public training or validation score history was retained for this fit.";
  return {
    markup: `<svg viewBox="0 0 760 115" role="img" class="min-w-[600px] max-w-full rounded-lg bg-slate-950 p-2" xmlns="http://www.w3.org/2000/svg"><text x="20" y="24" fill="#f8fafc" font-size="15">${stages} fitted stages · ${trees} tree${trees === 1 ? "" : "s"} per stage</text><text x="20" y="45" fill="#94a3b8" font-size="10">${shown < stages ? `First ${shown} stages shown` : "Fitted stage sequence"}</text>${marks}${scores.length ? `${scoreLine(train, "#38bdf8")}${scoreLine(validation, "#fbbf24")}<text x="20" y="112" fill="#94a3b8" font-size="10">${train.length ? "Training" : ""}${train.length && validation.length ? " · " : ""}${validation.length ? "Validation" : ""} score by iteration</text>` : `<text x="20" y="108" fill="#94a3b8" font-size="10">${scoreDescription}</text>`}</svg>`,
    description: `Stage count comes from the fitted estimator's public n_iter_ and n_trees_per_iteration_ attributes. ${scoreDescription} Individual histogram trees are not exposed by the public fitted-model interface; no private tree state is read.`,
  };
}

export function buildAgglomerativeHierarchyChart(inspection) {
  const children = inspection?.children;
  if (!Array.isArray(children) || !children.length || children.length > 100 ||
      children.some((row) => !Array.isArray(row) || row.length !== 2 || row.some((value) => !Number.isInteger(value) || value < 0))) return null;
  const leaves = children.length + 1;
  const distances = inspection.distances;
  const hasDistances = Array.isArray(distances) && distances.length >= children.length && distances.slice(0, children.length).every((value) => Number.isFinite(value));
  const depths = Array(leaves).fill(0);
  const counts = Array(leaves).fill(1);
  for (const [index, pair] of children.entries()) {
    const left = depths[pair[0]], right = depths[pair[1]];
    if (left === undefined || right === undefined || counts[pair[0]] === undefined || counts[pair[1]] === undefined) return null;
    depths.push(Math.max(left, right) + 1);
    counts.push(counts[pair[0]] + counts[pair[1]]);
  }
  const maxDepth = Math.max(1, ...depths.slice(leaves));
  const positions = Array.from({ length: leaves }, (_, index) => [30 + index * (700 / Math.max(1, leaves - 1)), 220]);
  const maxDistance = hasDistances ? Math.max(1e-12, ...distances.slice(0, children.length).map(Number)) : 1;
  const lines = [];
  children.forEach(([leftIndex, rightIndex], index) => {
    const left = positions[leftIndex], right = positions[rightIndex];
    if (!left || !right) return;
    const y = hasDistances ? 220 - Number(distances[index]) / maxDistance * 195 : 220 - depths[leaves + index] / maxDepth * 195;
    lines.push(`<path d="M${left[0]} ${left[1]} V${y} H${right[0]} V${right[1]}" fill="none" stroke="#38bdf8" stroke-width="1.2"><title>Merge ${index + 1}: ${counts[leaves + index]} observations</title></path>`);
    positions.push([(left[0] + right[0]) / 2, y]);
  });
  const title = hasDistances ? "Hierarchical clustering dendrogram" : "Agglomerative merge topology";
  const explanation = hasDistances
    ? "Vertical positions represent retained merge distances."
    : "Topology uses retained children_ only; vertical spacing represents merge depth and does not represent merge distances.";
  return {
    title,
    markup: `<svg viewBox="0 0 760 245" role="img" class="min-w-[600px] max-w-full rounded-lg bg-slate-950 p-2" xmlns="http://www.w3.org/2000/svg">${lines.join("")}</svg>`,
    description: `Fitted linkage structure for ${leaves} leaves. ${explanation}`,
  };
}
