const e = (value) => String(value).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const number = (host, name, value, min, max, step = 1) => `<label>${e(name)} <input type="number" data-value="${e(name)}" value="${value}" min="${min}" max="${max}" step="${step}" /></label>`;
const output = (host) => `<div class="demo-controls" data-controls></div><output class="demo-output" data-output></output>`;
const fixed = (value, digits = 4) => Number(value).toFixed(digits);

function draw(host, controls, render) {
  host.innerHTML = output(host);
  const controlsHost = host.querySelector("[data-controls]");
  controlsHost.innerHTML = controls;
  const update = () => { host.querySelector("[data-output]").textContent = render(host); };
  controlsHost.addEventListener("input", update);
  update();
}

export function renderDemo(id, host) {
  if (id === "hpo-grid-random") return draw(host, "", () => {
    const objective = (x, y) => (x - .68) ** 2 + .7 * (y - .31) ** 2 + .03 * Math.sin(11 * x + 3 * y);
    const grid = Array.from({ length: 25 }, (_, i) => [i % 5 / 4, Math.floor(i / 5) / 4]);
    let seed = 0x51f15e;
    const random = () => { seed = (1664525 * seed + 1013904223) >>> 0; return seed / 0x100000000; };
    const sampled = Array.from({ length: 10 }, () => [random(), random()]);
    const best = (items) => items.reduce((winner, point) => objective(...point) < objective(...winner) ? point : winner);
    const gridBest = best(grid); const randomBest = best(sampled);
    return `Synthetic objective only. Grid evaluated ${grid.length} predetermined points and found x=${fixed(gridBest[0], 2)}, y=${fixed(gridBest[1], 2)}, loss=${fixed(objective(...gridBest), 4)}. Fixed-seed random search evaluated ${sampled.length} points and found x=${fixed(randomBest[0], 3)}, y=${fixed(randomBest[1], 3)}, loss=${fixed(objective(...randomBest), 4)}. These finite samples do not establish a global optimum.`;
  });
  if (id === "hpo-halving") return draw(host, "", () => {
    const candidates = Array.from({ length: 9 }, (_, id) => ({ id: id + 1, quality: (id * 7 % 11) / 10, earlyBias: (id * 3 % 5) / 10 }));
    const rungs = [1, 3, 9];
    const report = [];
    let active = candidates;
    for (const resource of rungs) {
      const ranked = active.map((candidate) => ({ ...candidate, score: candidate.quality + candidate.earlyBias / resource }));
      ranked.sort((a, b) => a.score - b.score || a.id - b.id);
      const keep = resource === rungs.at(-1) ? ranked.length : Math.max(1, Math.ceil(ranked.length / 3));
      report.push(`resource ${resource}: ${ranked.length} candidates → survivors [${ranked.slice(0, keep).map((item) => item.id).join(", ")}]`);
      active = ranked.slice(0, keep);
    }
    return `${report.join("; ")}. Score is a fabricated deterministic function of candidate quality and an early-resource bias, not model performance; early ranking can mislead.`;
  });
  if (id === "hpo-acquisition") return draw(host, "", () => {
    const erf = (x) => { const sign = x < 0 ? -1 : 1; x = Math.abs(x); const t = 1 / (1 + .3275911 * x); return sign * (1 - (((((1.061405429*t - 1.453152027)*t + 1.421413741)*t - .284496736)*t + .254829592)*t) * Math.exp(-x*x)); };
    const cdf = (z) => .5 * (1 + erf(z / Math.SQRT2));
    const incumbent = .5; const margin = .01;
    const points = [{ name:"A", mean:.43, sd:.08 }, { name:"B", mean:.46, sd:.20 }, { name:"C", mean:.35, sd:.03 }];
    const values = points.map(({ name, mean, sd }) => { const z = (incumbent - margin - mean) / sd; const ei = (incumbent - margin - mean) * cdf(z) + sd * Math.exp(-z*z/2) / Math.sqrt(2*Math.PI); return `${name}: EI≈${fixed(Math.max(0, ei), 3)}, PI≈${fixed(cdf(z), 3)}, LCB(κ=1)=${fixed(mean-sd, 2)}`; });
    return `Illustrative minimization with incumbent ${incumbent} and improvement margin ${margin}. ${values.join("; ")}. LCB is μ−κσ; acquisition rankings depend on objective direction, predictive assumptions and chosen κ.`;
  });
  if (id === "hpo-exploration") return draw(host, number(host, "uncertainty weight κ", 1, 0, 4, .1), (root) => {
    const kappa = Number(root.querySelector("[data-value='uncertainty weight κ']").value);
    const candidates = [{ name:"A (lower predicted loss)", mean:.32, sd:.05 }, { name:"B (uncertain region)", mean:.40, sd:.24 }];
    return `For a minimization lower confidence bound μ−κσ with κ=${fixed(kappa, 1)}: ${candidates.map((point) => `${point.name} → ${fixed(point.mean-kappa*point.sd, 3)}`).join("; ")}. The values are fixed teaching inputs, not a fitted surrogate or recommendation.`;
  });
  if (id === "hpo-pareto") return draw(host, "", () => {
    const candidates = [{ id:"A", loss:.12, latency:90 }, { id:"B", loss:.16, latency:45 }, { id:"C", loss:.10, latency:130 }, { id:"D", loss:.19, latency:100 }, { id:"E", loss:.14, latency:70 }];
    const dominates = (a, b) => a.loss <= b.loss && a.latency <= b.latency && (a.loss < b.loss || a.latency < b.latency);
    const front = candidates.filter((candidate) => !candidates.some((other) => dominates(other, candidate)));
    return `Minimize synthetic validation loss and latency; nondominated candidates: ${front.map((item) => `${item.id}(loss=${item.loss}, latency=${item.latency} ms)`).join(", ")}. Candidate D is dominated. Values are illustrative, not measured MLBench results.`;
  });
  if (id === "hpo-evolution") return draw(host, "", () => {
    let seed = 0x6d2b79f5;
    const random = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 0x100000000; };
    const loss = (x) => (x - .73) ** 2 + .04 * Math.sin(19 * x);
    let population = Array.from({ length: 8 }, () => random());
    const history = [];
    for (let generation = 0; generation < 5; generation += 1) {
      population.sort((a, b) => loss(a) - loss(b));
      history.push(`g${generation}: best x=${fixed(population[0], 3)}, loss=${fixed(loss(population[0]), 4)}`);
      const next = population.slice(0, 2);
      while (next.length < 8) {
        const parent = population[Math.floor(random() * 4)];
        next.push(Math.max(0, Math.min(1, parent + (random() - .5) * .28)));
      }
      population = next;
    }
    return `${history.join("; ")}. Fixed-seed one-dimensional synthetic mutation/selection, 8 candidates × 5 generations; no crossover, ML fit, or global guarantee is implied.`;
  });
  if (id === "knn") return draw(host, number(host, "k", 3, 1, 5), (root) => {
    const k = Math.round(Number(root.querySelector("[data-value=k]").value));
    const points = [[0, 0, "A"], [1, 1, "A"], [2, 0, "B"], [3, 2, "B"], [4, 1, "B"]];
    const ranked = points.map(([x, y, label]) => ({ x, y, label, d: Math.hypot(x - 1.7, y - .9) })).sort((a, b) => a.d - b.d).slice(0, k);
    const vote = ranked.reduce((counts, item) => (counts[item.label] = (counts[item.label] || 0) + 1, counts), {});
    return `Query=(1.7, 0.9). Nearest: ${ranked.map((p) => `${p.label} at (${p.x},${p.y}), d=${fixed(p.d, 2)}`).join("; ")}. Uniform vote: ${Object.entries(vote).sort((a,b)=>b[1]-a[1])[0][0]}.`;
  });
  if (id === "naive-bayes") return draw(host, number(host, "alpha", 1, 0, 5, .1), (root) => {
    const alpha = Number(root.querySelector("[data-value=alpha]").value);
    const counts = { A: { prior: 6, red: 3, round: 4, n: 8 }, B: { prior: 4, red: 1, round: 2, n: 6 } };
    const scores = Object.entries(counts).map(([label, c]) => {
      const prior = c.prior / 10;
      const pRed = (c.red + alpha) / (c.n + 2 * alpha);
      const pRound = (c.round + alpha) / (c.n + 2 * alpha);
      return [label, prior * pRed * pRound];
    });
    const total = scores.reduce((sum, item) => sum + item[1], 0);
    return `For features red=yes, round=yes: unnormalized scores ${scores.map(([c,p])=>`${c}=${fixed(p)}`).join(", ")}; normalized posterior ${scores.map(([c,p])=>`${c}=${fixed(p/total)}`).join(", ")}. Additive smoothing α=${alpha}. Conditional independence is an assumption.`;
  });
  if (id === "tree-entropy") return draw(host, number(host, "left class-A", 4, 0, 4), (root) => {
    const leftA = Number(root.querySelector("[data-value='left class-A']").value);
    const entropy = (a, b) => { const n = a + b; if (!n || !a || !b) return 0; const p = a / n; return -p * Math.log2(p) - (1 - p) * Math.log2(1 - p); };
    const parent = entropy(8, 4); const left = entropy(leftA, 4 - leftA); const right = entropy(8 - leftA, leftA);
    const gain = parent - (4 / 12) * left - (8 / 12) * right;
    return `Parent has 8 class-A and 4 class-B rows; H=${fixed(parent, 3)} bits. Child sizes are 4 and 8 with entropies ${fixed(left, 3)} and ${fixed(right, 3)}. Weighted information gain=${fixed(gain, 3)} bits. ID3 chooses a categorical split by gain; CART remains CART even when using entropy.`;
  });
  if (id === "linear-regression") return draw(host, "", () => {
    const points = [[0, 1], [1, 2], [2, 2], [3, 4], [4, 5]];
    const xMean = points.reduce((s,p)=>s+p[0],0)/points.length; const yMean = points.reduce((s,p)=>s+p[1],0)/points.length;
    const slope = points.reduce((s,p)=>s+(p[0]-xMean)*(p[1]-yMean),0)/points.reduce((s,p)=>s+(p[0]-xMean)**2,0);
    const intercept = yMean - slope*xMean; const sse = points.reduce((s,p)=>s+(p[1]-(intercept+slope*p[0]))**2,0);
    return `Fixed points ${points.map(p=>`(${p[0]},${p[1]})`).join(" ")}. OLS line: ŷ=${fixed(intercept,2)} + ${fixed(slope,2)}x; residual sum of squares=${fixed(sse,2)}. No fitted MLBench estimator is used.`;
  });
  if (id === "sigmoid") return draw(host, number(host, "z", 0, -10, 10, .1), (root) => {
    const z = Number(root.querySelector("[data-value=z]").value); return `σ(${fixed(z,2)}) = 1/(1+e⁻ᶻ) = ${fixed(1/(1+Math.exp(-z)),5)}. This maps a logit to [0,1]; it is not automatically a calibrated probability.`;
  });
  if (id === "kmeans") return draw(host, `${number(host, "centroid 1", 1, -2, 10, .1)}${number(host, "centroid 2", 7, -2, 10, .1)}`, (root) => {
    const c1 = Number(root.querySelector("[data-value='centroid 1']").value); const c2 = Number(root.querySelector("[data-value='centroid 2']").value);
    const points = [0, 1, 2, 6, 7, 9]; const groups = [[], []];
    for (const p of points) groups[Math.abs(p-c1) <= Math.abs(p-c2) ? 0 : 1].push(p);
    return `One assignment step for x={${points.join(", ")}}: center ${fixed(c1,1)} receives {${groups[0].join(", ")}}; center ${fixed(c2,1)} receives {${groups[1].join(", ")}}. K-Means alternates assignments and means; this demo stops after one assignment.`;
  });
  if (id === "pca") return draw(host, number(host, "angle degrees", 45, 0, 180), (root) => {
    const angle = Number(root.querySelector("[data-value='angle degrees']").value) * Math.PI / 180; const v = [Math.cos(angle), Math.sin(angle)];
    const points = [[2,1],[-1,2],[0,-1]]; return `Direction v=(${fixed(v[0],3)},${fixed(v[1],3)}). Projection scores x·v: ${points.map((p)=>`(${p.join(",")})→${fixed(p[0]*v[0]+p[1]*v[1],3)}`).join("; ")}. This chosen direction is illustrative, not estimated as a principal component.`;
  });
  if (id === "confusion") return draw(host, `${number(host,"TP",8,0,100)}${number(host,"FP",2,0,100)}${number(host,"FN",3,0,100)}${number(host,"TN",7,0,100)}`, (root) => {
    const v = Object.fromEntries(["TP","FP","FN","TN"].map((key)=>[key,Number(root.querySelector(`[data-value='${key}']`).value)]));
    const ratio = (a,b) => a+b ? fixed(a/(a+b),3) : "undefined (zero denominator)";
    const precision = v.TP+v.FP ? v.TP/(v.TP+v.FP) : null; const recall = v.TP+v.FN ? v.TP/(v.TP+v.FN) : null;
    return `Rows actual / columns predicted: [[TP ${v.TP}, FN ${v.FN}], [FP ${v.FP}, TN ${v.TN}]]. Accuracy=${ratio(v.TP+v.TN,v.TP+v.FP+v.FN+v.TN)}; precision=${ratio(v.TP,v.TP+v.FP)}; recall=${ratio(v.TP,v.TP+v.FN)}; F1=${precision===null||recall===null||precision+recall===0?"undefined":fixed(2*precision*recall/(precision+recall),3)}.`;
  });
  if (id === "q-learning") return draw(host, `${number(host,"Q(s,a)",0,-20,20,.1)}${number(host,"reward",1,-20,20,.1)}${number(host,"next max Q",2,-20,20,.1)}${number(host,"alpha",.5,0,1,.05)}${number(host,"gamma",.9,0,1,.05)}`, (root) => {
    const get = (key) => Number(root.querySelector(`[data-value='${key}']`).value); const q=get("Q(s,a)"),r=get("reward"),next=get("next max Q"),a=get("alpha"),g=get("gamma");
    return `Qnew = Q + α[r + γ maxQ′ − Q] = ${fixed(q,3)} + ${fixed(a,2)}[${fixed(r,2)} + ${fixed(g,2)}·${fixed(next,2)} − ${fixed(q,3)}] = ${fixed(q+a*(r+g*next-q),4)}.`;
  });
  if (id === "sarsa") return draw(host, `${number(host,"Q(s,a)",0,-20,20,.1)}${number(host,"reward",1,-20,20,.1)}${number(host,"next selected Q",2,-20,20,.1)}${number(host,"alpha",.5,0,1,.05)}${number(host,"gamma",.9,0,1,.05)}`, (root) => {
    const get = (key) => Number(root.querySelector(`[data-value='${key}']`).value); const q=get("Q(s,a)"),r=get("reward"),next=get("next selected Q"),a=get("alpha"),g=get("gamma");
    return `SARSA uses the value of the next action actually selected by the behavior policy: Qnew=Q+α[r+γQ(s′,a′)−Q]=${fixed(q+a*(r+g*next-q),4)}. This differs from Q-Learning's max over next actions.`;
  });
  if (id === "tree-gini") return draw(host, number(host,"left class-A",4,0,4), (root) => {
    const leftA=Number(root.querySelector("[data-value='left class-A']").value);
    const impurity=(a,b,kind)=>{const n=a+b;if(!n)return 0;const p=a/n,q=b/n;return kind==="gini"?1-p*p-q*q:(p? -p*Math.log2(p):0)+(q? -q*Math.log2(q):0)};
    const split=(kind)=>{const parent=impurity(8,4,kind),left=impurity(leftA,4-leftA,kind),right=impurity(8-leftA,leftA,kind);return [parent,(4*left+8*right)/12,parent-(4*left+8*right)/12]};
    const [eh,ew,eg]=split("entropy"),[gh,gw,gg]=split("gini");
    return `For a parent with 8 A and 4 B rows, children sizes 4 and 8: entropy H(parent)=${fixed(eh,3)}, weighted child entropy=${fixed(ew,3)}, information gain=${fixed(eg,3)} bits. Gini(parent)=${fixed(gh,3)}, weighted child Gini=${fixed(gw,3)}, decrease=${fixed(gg,3)}. These are split criteria, not interchangeable algorithms.`;
  });
  if (id === "gradient-descent") return draw(host, `${number(host,"start x",0,-10,10,.1)}${number(host,"learning rate η",.2,0,.5,.01)}${number(host,"steps",5,1,50)}`, (root) => {
    let x=Number(root.querySelector("[data-value='start x']").value);const eta=Number(root.querySelector("[data-value='learning rate η']").value);const steps=Math.max(1,Math.min(50,Math.round(Number(root.querySelector("[data-value=steps]").value))));const path=[x];
    for(let i=0;i<steps;i++){x-=eta*2*(x-3);path.push(x)}
    return `Objective f(x)=(x−3)², derivative 2(x−3). After ${steps} bounded steps at η=${fixed(eta,2)}: x=${fixed(x,5)}, f(x)=${fixed((x-3)**2,6)}. For this quadratic, convergence requires 0<η<1; η≤0.5 avoids sign oscillation.`;
  });
  if (id === "linear-system") return draw(host, `${number(host,"a",2,-20,20,.1)}${number(host,"b",1,-20,20,.1)}${number(host,"c",5,-20,20,.1)}${number(host,"d",1,-20,20,.1)}${number(host,"e",3,-20,20,.1)}${number(host,"f",7,-20,20,.1)}`, (root) => {
    const get=(key)=>Number(root.querySelector(`[data-value='${key}']`).value);const a=get("a"),b=get("b"),c=get("c"),d=get("d"),e=get("e"),f=get("f");const det=a*e-b*d;
    if(Math.abs(det)<1e-12)return `No unique solution: determinant ae−bd=${fixed(det,8)} is numerically zero at the demonstration tolerance.`;
    const x=(c*e-b*f)/det,y=(a*f-c*d)/det;
    return `Gaussian elimination on ${fixed(a,2)}x+${fixed(b,2)}y=${fixed(c,2)} and ${fixed(d,2)}x+${fixed(e,2)}y=${fixed(f,2)} gives determinant ${fixed(det,4)} and solution x=${fixed(x,5)}, y=${fixed(y,5)}. This is a direct method; no ML estimator is called.`;
  });
  if (id === "root-finding") return draw(host, number(host,"bisection steps",8,1,20), (root) => {
    const steps=Math.max(1,Math.min(20,Math.round(Number(root.querySelector("[data-value='bisection steps']").value))));let left=1,right=2;const fn=(x)=>x*x*x-x-2;const midpoints=[];
    for(let i=0;i<steps;i++){const middle=(left+right)/2;midpoints.push(middle);if(fn(left)*fn(middle)<=0)right=middle;else left=middle}
    const estimate=(left+right)/2;
    return `Bisection for f(x)=x³−x−2 on [1,2], where endpoint signs differ. Midpoints: ${midpoints.map((value)=>fixed(value,5)).join(", ")}. Final interval [${fixed(left,6)}, ${fixed(right,6)}], estimate=${fixed(estimate,6)}, absolute error bound ≤${fixed((right-left)/2,7)}. The bracket is preserved each step.`;
  });
  if (id === "exploration") return draw(host, number(host,"epsilon",.2,0,1,.01), (root) => {
    const epsilon=Number(root.querySelector("[data-value=epsilon]").value);const greedy=1-epsilon+epsilon/3,other=epsilon/3;
    return `For three actions with one unique greedy action, ε-greedy selects it with probability 1−ε+ε/3=${fixed(greedy,4)} and each other action with ε/3=${fixed(other,4)}. This is an exploration policy, not a solver or optimizer.`;
  });
  if (id === "dbscan") return draw(host, `${number(host,"radius ε",.7,.1,2,.1)}${number(host,"min_samples",3,2,5)}`, (root) => {
    const epsilon=Number(root.querySelector("[data-value='radius ε']").value);const minSamples=Math.round(Number(root.querySelector("[data-value=min_samples]").value));const points=[[0,0],[.5,0],[1,0],[4,0],[4.5,0]];
    const counts=points.map((point)=>points.reduce((n,other)=>n+(Math.hypot(point[0]-other[0],point[1]-other[1])<=epsilon?1:0),0));const core=counts.map((count)=>count>=minSamples);const kinds=points.map((point,i)=>core[i]?"core":points.some((other,j)=>core[j]&&Math.hypot(point[0]-other[0],point[1]-other[1])<=epsilon)?"border":"noise");
    return `Fixed points ${points.map((p)=>`(${p.join(",")})`).join(" ")}; closed ε-neighborhood counts=${counts.join(", ")}. With ε=${fixed(epsilon,2)} and min_samples=${minSamples}: ${kinds.map((kind,i)=>`p${i+1}=${kind}`).join(", ")}. DBSCAN uses density reachability; this bounded example classifies neighborhoods only.`;
  });
  if (id === "hierarchical") return draw(host, "", () => {
    const left=[[0,0],[1,0]],right=[[4,0],[5,1]];const pairs=left.flatMap((a,i)=>right.map((b,j)=>({i,j,d:Math.hypot(a[0]-b[0],a[1]-b[1])}))).sort((a,b)=>a.d-b.d);const best=pairs[0];
    return `Single-link distance between clusters A={(0,0),(1,0)} and B={(4,0),(5,1)} is min Euclidean cross-cluster distance=${fixed(best.d,4)}, between A${best.i+1} and B${best.j+1}. This is an actual distance for these points, not a synthetic merge level.`;
  });
  if (id === "label-propagation") return draw(host, number(host,"iterations",4,1,10), (root) => {
    const iterations=Math.max(1,Math.min(10,Math.round(Number(root.querySelector("[data-value=iterations]").value))));let scores=[1,.5,.5,0];
    for(let step=0;step<iterations;step++){const next=[1,(scores[0]+scores[2])/2,(scores[1]+scores[3])/2,0];scores=next}
    return `On a four-node chain with endpoint labels clamped to 1 and 0, synchronous neighbor averaging for ${iterations} iterations yields scores [${scores.map((value)=>fixed(value,4)).join(", ")}]. This is a small graph illustration; it is not the full fitted LabelPropagation estimator.`;
  });
  if (id === "bias-variance") return draw(host, "", () => {
    const points = Array.from({length: 11}, (_, i) => { const x = i / 10; const bias = .72 * (1-x) ** 2 + .05; const variance = .08 + .75 * x ** 2; return [x,bias,variance,bias+variance]; });
    const poly = (index, color) => points.map((p,i)=>`${i?"L":"M"}${30+p[0]*280},${160-p[index]*125}`).join(" ");
    const svg = `<svg viewBox="0 0 330 180" role="img" aria-label="Illustrative bias variance curves"><path d="M30 160H310M30 160V18" stroke="#64748b" fill="none"/><path d="${poly(1)}" stroke="#38bdf8" fill="none"/><path d="${poly(2)}" stroke="#fb7185" fill="none"/><path d="${poly(3)}" stroke="#a3e635" fill="none"/><text x="230" y="35" fill="#38bdf8">bias²</text><text x="230" y="52" fill="#fb7185">variance</text><text x="230" y="69" fill="#a3e635">sum</text></svg>`;
    host.querySelector("[data-controls]").innerHTML = svg; return "Conceptual deterministic curves only; not measured from MLBench data. Model complexity is a qualitative horizontal axis and irreducible noise is omitted.";
  });
  host.textContent = "Unknown demonstration.";
}
