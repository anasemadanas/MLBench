const escapeXml = (value) => String(value ?? "").replace(/[&<>\"']/g, (character) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&apos;",
}[character]));

const short = (value, max = 42) => {
  const text = String(value ?? "");
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
};

function node(id, x, y, title, subtitle = "") {
  const label = escapeXml(short(title, 25));
  const detail = subtitle ? `<text class="node-detail" x="${x + 12}" y="${y + 61}">${escapeXml(short(subtitle, 29))}</text>` : "";
  return `<g class="architecture-node" data-node-id="${escapeXml(id)}"><title>${escapeXml(`${title}${subtitle ? ` · ${subtitle}` : ""}`)}</title><rect x="${x}" y="${y}" width="190" height="78" rx="12"/><text class="node-title" x="${x + 12}" y="${y + 31}">${label}</text>${detail}</g>`;
}

function edge(x1, y1, x2, y2, label = "") {
  const mid = (x1 + x2) / 2;
  const text = label ? `<text class="edge-label" x="${mid}" y="${(y1 + y2) / 2 - 7}">${escapeXml(short(label, 34))}</text>` : "";
  return `<path class="architecture-edge" d="M${x1} ${y1} C${mid} ${y1}, ${mid} ${y2}, ${x2} ${y2}" marker-end="url(#arrow)"/>${text}`;
}

/** Render only estimator/component facts retained by the fitted-model inspector. */
export function buildEnsembleSvg(architecture, { maxNodes = 20 } = {}) {
  if (!architecture || !Array.isArray(architecture.components)) return null;
  const components = architecture.components.slice(0, Math.max(1, Math.min(20, maxNodes)));
  const kind = architecture.kind;
  if (!components.length && !architecture.final_estimator) return null;

  const width = kind === "boosting" ? 760 : 940;
  const height = kind === "boosting" ? 128 + components.length * 104 + 110 : Math.max(370, components.length * 104 + 170);
  const pieces = ['<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="#64748b"/></marker></defs>'];
  const inputX = 30, componentX = kind === "boosting" ? 350 : 285, outputX = kind === "stacking" ? 700 : 690;

  if (kind === "boosting") {
    const centerX = 285;
    pieces.push(node("input", centerX, 24, "Initial prediction", "Fitted estimator baseline"));
    let previousBottom = 102;
    components.forEach((component, index) => {
      const y = 128 + index * 104;
      const stageName = component.stage ? `Stage ${component.stage}` : component.name;
      const componentName = `${stageName}: ${component.class_name}`;
      pieces.push(node(`component-${index}`, centerX, y, componentName, architecture.learning_rate == null ? "Fitted stage" : `Learning rate ${architecture.learning_rate}`));
      pieces.push(`<path class="architecture-edge" d="M380 ${previousBottom} V${y}" marker-end="url(#arrow)"/>`);
      previousBottom = y + 78;
    });
    const outY = 128 + components.length * 104;
    pieces.push(node("output", centerX, outY, "Fitted prediction", "Stage contributions combined"));
    pieces.push(`<path class="architecture-edge" d="M380 ${previousBottom} V${outY}" marker-end="url(#arrow)"/>`);
  } else {
    const centerY = Math.floor(height / 2);
    pieces.push(node("input", inputX, centerY - 39, "Input features"));
    if (kind === "stacking") {
      const metaY = centerY - 39;
      const final = architecture.final_estimator;
      components.forEach((component, index) => {
        const y = 30 + index * 104;
        pieces.push(node(`component-${index}`, componentX, y, `${component.name}: ${component.class_name}`, component.wrapper_class ? `Wrapped by ${component.wrapper_class}` : "Fitted base estimator"));
        pieces.push(edge(220, centerY, componentX, y + 39));
      });
      pieces.push(node("meta", 480, metaY, "Meta features", architecture.passthrough ? "Base outputs + original features" : "Out-of-fold base outputs"));
      components.forEach((_, index) => {
        const y = 30 + index * 104;
        pieces.push(edge(componentX + 190, y + 39, 480, metaY + 39));
      });
      if (architecture.passthrough) pieces.push(edge(220, centerY, 480, metaY + 39, "passthrough features"));
      if (final) {
        pieces.push(node("final-estimator", 710, metaY, `${final.name}: ${final.class_name}`, "Fitted final estimator"));
        pieces.push(edge(670, metaY + 39, 710, metaY + 39));
        pieces.push(node("output", 710, metaY + 110, "Model output"));
        pieces.push(edge(805, metaY + 78, 805, metaY + 110));
      }
    } else {
      components.forEach((component, index) => {
        const y = 30 + index * 104;
        const weight = component.weight === undefined ? "" : `weight ${Number(component.weight).toPrecision(4)}`;
        pieces.push(node(`component-${index}`, componentX, y, `${component.name}: ${component.class_name}`, weight || component.wrapper_class || "Fitted estimator"));
        pieces.push(edge(220, centerY, componentX, y + 39));
      });
      pieces.push(node("aggregator", outputX, centerY - 39, "Ensemble aggregation", architecture.aggregation));
      components.forEach((_, index) => {
        const y = 30 + index * 104;
        pieces.push(edge(componentX + 190, y + 39, outputX, centerY));
      });
      pieces.push(node("output", outputX, centerY + 110, "Model output"));
      pieces.push(edge(outputX + 95, centerY + 39, outputX + 95, centerY + 110));
    }
  }

  const omitted = Math.max(0, Number(architecture.components.length) - components.length);
  const note = omitted || architecture.truncated
    ? `<text class="diagram-note" x="24" y="${height - 18}">${omitted ? `${omitted} fitted component(s) omitted from this bounded diagram.` : "Additional fitted components were omitted by the retained artifact limit."}</text>`
    : "";
  return `<svg xmlns="http://www.w3.org/2000/svg" class="ensemble-architecture" viewBox="0 0 ${width} ${height}" role="img" aria-label="${escapeXml(architecture.estimator_class)} fitted architecture"><style>.architecture-node rect{fill:#172554;stroke:#38bdf8;stroke-width:1.5}.node-title{fill:#f8fafc;font:600 13px system-ui,sans-serif}.node-detail,.edge-label,.diagram-note{fill:#cbd5e1;font:11px system-ui,sans-serif}.architecture-edge{fill:none;stroke:#64748b;stroke-width:1.6}</style>${pieces.join("")}${note}</svg>`;
}
