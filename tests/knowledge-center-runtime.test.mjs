import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { createServer } from "node:net";
import test from "node:test";

const browserPath = process.env.MLBENCH_BROWSER || [
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
].find(existsSync);
const pythonPath = process.env.MLBENCH_PYTHON || resolve(".venv/Scripts/python.exe");

function freePort() {
  return new Promise((resolvePort, reject) => {
    const server = createServer();
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const port = server.address().port;
      server.close((error) => error ? reject(error) : resolvePort(port));
    });
  });
}

async function waitFor(check, message, timeoutMs = 12000) {
  const expires = Date.now() + timeoutMs;
  while (Date.now() < expires) {
    try { const value = await check(); if (value) return value; } catch { /* server or browser is still starting */ }
    await new Promise((resolveWait) => setTimeout(resolveWait, 100));
  }
  throw new Error(message);
}

test("Knowledge Center browser initializes, expands, searches, and survives discovery failure", {
  skip: !browserPath || !existsSync(pythonPath) || typeof WebSocket === "undefined",
  timeout: 60000,
}, async () => {
  const appPort = await freePort();
  const debugPort = await freePort();
  const profile = mkdtempSync(join(tmpdir(), "mlbench-knowledge-browser-"));
  const server = spawn(pythonPath, ["-c", `from werkzeug.serving import make_server; from app import app; make_server("127.0.0.1", ${appPort}, app).serve_forever()`], {
    cwd: process.cwd(), stdio: "ignore",
  });
  let browser;
  let socket;
  try {
    const base = `http://127.0.0.1:${appPort}`;
    await waitFor(async () => (await fetch(`${base}/knowledge-center.html`)).ok, "Flask test server did not start");
    browser = spawn(browserPath, [
      "--headless=new", "--disable-gpu", "--disable-background-networking", "--no-first-run", "--no-default-browser-check",
      `--remote-debugging-port=${debugPort}`, `--user-data-dir=${profile}`, "--window-size=1440,1000", `${base}/knowledge-center.html`,
    ], { stdio: "ignore" });
    const targets = await waitFor(async () => {
      const items = await (await fetch(`http://127.0.0.1:${debugPort}/json`)).json();
      return items.find((item) => item.type === "page" && item.url.includes("knowledge-center.html"));
    }, "Headless browser did not expose the local Knowledge Center tab");
    socket = new WebSocket(targets.webSocketDebuggerUrl);
    await new Promise((resolveOpen, rejectOpen) => {
      socket.addEventListener("open", resolveOpen, { once: true });
      socket.addEventListener("error", rejectOpen, { once: true });
    });
    let nextId = 0;
    const pending = new Map();
    const exceptions = [];
    socket.addEventListener("message", (event) => {
      const message = JSON.parse(event.data);
      if (message.method === "Runtime.exceptionThrown") exceptions.push(message.params.exceptionDetails.exception?.description || message.params.exceptionDetails.text);
      if (message.id && pending.has(message.id)) {
        const handlers = pending.get(message.id);
        pending.delete(message.id);
        if (message.error) handlers.reject(new Error(message.error.message)); else handlers.resolve(message);
      }
    });
    const cdp = (method, params = {}) => new Promise((resolveCall, rejectCall) => {
      const id = ++nextId;
      pending.set(id, { resolve: resolveCall, reject: rejectCall });
      socket.send(JSON.stringify({ id, method, params }));
    });
    const evaluate = async (expression) => {
      const response = await cdp("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
      if (response.result.exceptionDetails) throw new Error(response.result.exceptionDetails.exception?.description || "Browser evaluation failed");
      return response.result.result.value;
    };
    const wait = (ms) => new Promise((resolveWait) => setTimeout(resolveWait, ms));
    await cdp("Runtime.enable"); await cdp("Page.enable"); await cdp("Network.enable");
    await cdp("Network.setCacheDisabled", { cacheDisabled: true });
    await waitFor(async () => {
      const value = await evaluate(`JSON.stringify({status:document.querySelector('#coverageStatus')?.textContent,domains:document.querySelectorAll('#encyclopediaList .knowledge-domain').length})`);
      const state = JSON.parse(value || "{}");
      return state.domains > 0 && !state.status?.startsWith("Loading") ? state : null;
    }, "Knowledge Center did not finish local catalog initialization");
    const details = JSON.parse(await evaluate(`(async()=>{document.querySelector('#encyclopediaTab').click();await new Promise(r=>setTimeout(r,300));const find=(parent,selector,text)=>[...parent.querySelectorAll(selector)].find(x=>x.querySelector(':scope>summary').textContent.trim().startsWith(text));const root=find(document.querySelector('#encyclopediaList'),'.knowledge-domain','Machine Learning');if(!root)throw Error('Machine Learning domain missing');root.querySelector(':scope>summary').click();await new Promise(r=>setTimeout(r,50));const sup=find(root,'.knowledge-paradigm','Supervised');if(!sup)throw Error('Supervised paradigm missing');sup.querySelector(':scope>summary').click();await new Promise(r=>setTimeout(r,50));const cls=find(sup,'.knowledge-category','Classification');if(!cls)throw Error('Classification category missing');cls.querySelector(':scope>summary').click();await new Promise(r=>setTimeout(r,50));const families=[...cls.querySelectorAll('.knowledge-family')];if(!families.length)throw Error('Classification families missing');let family;for(const candidate of families){candidate.querySelector(':scope>summary').click();await new Promise(r=>setTimeout(r,60));if(candidate.querySelector('details.card')){family=candidate;break}}if(!family)throw Error('No Classification family rendered an algorithm card');const card=family.querySelector('details.card');card.querySelector(':scope>summary').click();await new Promise(r=>setTimeout(r,100));return JSON.stringify({paradigms:root.querySelectorAll('.knowledge-paradigm').length,categories:sup.querySelectorAll('.knowledge-category').length,families:families.length,articleLength:card.querySelector('.card-body').textContent.length,green:family.querySelectorAll('.support-green').length,amber:family.querySelectorAll('.support-amber').length,red:family.querySelectorAll('.support-red').length})})()`));
    assert.ok(details.paradigms >= 5, "Machine Learning must expand to its paradigms");
    assert.ok(details.categories >= 2, "Supervised Learning must show Classification and Regression");
    assert.ok(details.families > 0, "Classification must show algorithm families");
    assert.ok(details.articleLength > 1000, "Opening an algorithm must render its actual scientific details");
    assert.ok(details.green > 0 && details.amber > 0 && details.red > 0, "expanded articles must retain supported, restricted, and unsupported states");

    const views = JSON.parse(await evaluate(`(async()=>{document.querySelector('#taxonomyTab').click();await new Promise(r=>setTimeout(r,400));const roots=[...document.querySelectorAll('#algorithmList > details.knowledge-domain')];const labels=roots.map(x=>x.querySelector(':scope>summary').textContent.trim().replace(/\\s+\\d+ unique records$/,''));const invalid=labels.filter(x=>['Classification','Regression','Clustering','Recommendation and learning to rank','contrastive_learning'].includes(x));const root=roots.find(x=>x.querySelector(':scope>summary').textContent.trim().startsWith('Machine Learning'));if(!root)throw Error('No Machine Learning root; roots='+labels.join('|'));root.querySelector(':scope>summary').click();await new Promise(r=>setTimeout(r,50));const find=(parent,selector,text)=>[...parent.querySelectorAll(selector)].find(x=>x.querySelector(':scope>summary').textContent.trim().startsWith(text));const machineParadigms=[...root.querySelectorAll(':scope>.knowledge-domain-content>.knowledge-paradigm')].map(x=>x.querySelector(':scope>summary').textContent.trim().replace(/\\s+\\d+ descendants$/,''));const additionalParadigms=Boolean(find(root,'.knowledge-category','Additional Learning Paradigms'));const supervised=find(root,'.knowledge-paradigm','Supervised Learning');if(!supervised)throw Error('Supervised Learning missing');supervised.querySelector(':scope>summary').click();await new Promise(r=>setTimeout(r,50));const supervisedCategories=[...supervised.querySelectorAll('.knowledge-category')].map(x=>x.querySelector(':scope>summary').textContent.trim());const unsupervised=find(root,'.knowledge-paradigm','Unsupervised Learning');if(!unsupervised)throw Error('Unsupervised Learning missing');unsupervised.querySelector(':scope>summary').click();await new Promise(r=>setTimeout(r,50));const unsupervisedCategories=[...unsupervised.querySelectorAll('.knowledge-category')].map(x=>x.querySelector(':scope>summary').textContent.trim());const self=find(root,'.knowledge-paradigm','Self-Supervised Learning');if(!self)throw Error('Self-Supervised Learning missing');self.querySelector(':scope>summary').click();await new Promise(r=>setTimeout(r,50));const contrastive=find(self,'.knowledge-category','Contrastive Representation Learning');const specialized=roots.find(x=>x.querySelector(':scope>summary').textContent.trim().startsWith('Specialized Applications'));specialized.querySelector(':scope>summary').click();await new Promise(r=>setTimeout(r,50));const recommendation=find(specialized,'.knowledge-category','Recommendation and learning to rank');const graphStart=performance.now();document.querySelector('#graphTab').click();const graphInitialOpenSyncMs=performance.now()-graphStart;await new Promise(r=>setTimeout(r,150));const graphRoots=[...document.querySelectorAll('#taxonomyGraph .graph-node-domain')].filter(x=>x.dataset.graphNodeId!=='domain:machine-learning-knowledge-center').sort((a,b)=>Number(a.querySelector('rect').getAttribute('y'))-Number(b.querySelector('rect').getAttribute('y'))).map(x=>x.dataset.graphNodeId);document.querySelector('#encyclopediaTab').click();await new Promise(r=>setTimeout(r,100));const encyclopediaRoots=[...document.querySelectorAll('#encyclopediaList > details.knowledge-domain')].map(x=>x.querySelector(':scope>summary').textContent.trim().replace(/\\s+\\d+ unique records$/,''));return JSON.stringify({labels,invalid,rootDetails:roots.map(x=>({id:x.dataset.taxonomyDomain,text:x.querySelector(':scope>summary').textContent,count:Number(x.querySelector(':scope>summary').textContent.match(/(\\d+) unique records$/)?.[1]||0)})),supervisedCategories,unsupervisedCategories,contrastive:contrastive?.querySelector(':scope>summary').textContent.trim()||'',recommendation:Boolean(recommendation),graphRoots,encyclopediaRoots,machineParadigms,additionalParadigms,paradigms:root.querySelectorAll('.knowledge-paradigm').length,graphNodes:document.querySelectorAll('#taxonomyGraph .graph-node').length,graphEdges:document.querySelectorAll('#taxonomyGraph .graph-edge').length,graphInitialOpenSyncMs})})()`));
    const expectedDomains = ["Machine Learning", "Deep Learning and Neural Networks", "Generative AI", "Classical AI and Search", "Mathematical and Statistical Foundations", "Learning Strategies", "Specialized Applications", "ML Engineering and Methodology"];
    console.log(`Knowledge graph first-open sync time (Edge): ${views.graphInitialOpenSyncMs.toFixed(2)} ms`);
    const expectedGraphDomainIds = ["domain:machine-learning", "domain:deep-learning-and-neural-networks", "domain:generative-ai", "domain:classical-ai-and-search", "domain:mathematical-and-statistical-foundations", "domain:learning-strategies", "domain:specialized-applications", "domain:ml-engineering-and-methodology"];
    assert.deepEqual(views.labels, expectedDomains, `actual Tree View top-level domains must match the scientific order: ${JSON.stringify(views)}`);
    assert.ok(views.rootDetails.every((root) => root.count > 0), "unfiltered top-level domains must not be empty");
    assert.deepEqual(views.invalid, [], "duplicate or raw category identifiers must not appear at top level");
    assert.ok(views.supervisedCategories.some((name) => name.startsWith("Classification")) && views.supervisedCategories.some((name) => name.startsWith("Regression")), "Classification and Regression belong under Supervised Learning");
    assert.ok(views.unsupervisedCategories.some((name) => name.startsWith("Clustering")), "Clustering belongs under Unsupervised Learning");
    const cleanCategories = (items) => items.map((name) => name.replace(/\s+\d+ descendants$/, ""));
    assert.deepEqual(cleanCategories(views.supervisedCategories), ["Classification", "Regression"]);
    assert.deepEqual(cleanCategories(views.unsupervisedCategories), ["Clustering", "Dimensionality Reduction and Representation Learning", "Unsupervised Anomaly Detection", "Association Rule Learning"]);
    assert.deepEqual(views.machineParadigms, ["Supervised Learning", "Unsupervised Learning", "Semi-Supervised Learning", "Self-Supervised Learning", "Reinforcement Learning"]);
    assert.ok(views.additionalParadigms, "Additional Learning Paradigms remains directly under Machine Learning");
    assert.ok(views.contrastive.startsWith("Contrastive Representation Learning"), "contrastive_learning must render as a scientific category name");
    assert.ok(views.recommendation, "recommendation and ranking remain under Specialized Applications");
    assert.deepEqual(views.graphRoots, expectedGraphDomainIds, "Graph View must use the same ordered canonical top level");
    assert.deepEqual(views.encyclopediaRoots, expectedDomains, "Encyclopedia must use the same ordered canonical top level");
    assert.ok(views.paradigms >= 5, "Tree View must expand Machine Learning to its paradigms");
    assert.ok(views.graphNodes > 1 && views.graphEdges > 0, "Graph View must render nodes and relationships");

    const treeUse = JSON.parse(await evaluate(`(async()=>{const tick=()=>new Promise(r=>setTimeout(r,30));document.querySelector('#taxonomyTab').click();await tick();const find=(parent,selector,text)=>[...parent.querySelectorAll(selector)].find(x=>x.querySelector(':scope>summary').textContent.trim().startsWith(text));const root=find(document.querySelector('#algorithmList'),'.knowledge-domain','Machine Learning');root.querySelector(':scope>summary').click();await tick();const supervised=find(root,'.knowledge-paradigm','Supervised Learning');supervised.querySelector(':scope>summary').click();await tick();const category=find(supervised,'.knowledge-category','Classification');category.querySelector(':scope>summary').click();await tick();const family=category.querySelector('.knowledge-family');family.querySelector(':scope>summary').click();await tick();const rows=[...family.querySelectorAll('.taxonomy-record-list li')];const summary=document.querySelector('#taxonomySelection').textContent;const fullBodies=document.querySelectorAll('#algorithmList .card-body,#algorithmList .encyclopedia-body').length;const button=family.querySelector('[data-taxonomy-open-article]');if(!button)throw Error('Tree has no direct full-article navigation');button.click();await new Promise(r=>setTimeout(r,120));const opened=document.querySelector('#encyclopediaList details.card[open]');return JSON.stringify({rows:rows.length,fullBodies,summary,encyclopediaSelected:document.querySelector('#encyclopediaTab').getAttribute('aria-selected'),openedArticle:Boolean(opened),articleBodyLength:opened?.querySelector('.card-body')?.textContent.length||0,graph:document.querySelectorAll('#taxonomyGraph .graph-node').length})})()`));
    assert.ok(treeUse.rows > 0 && treeUse.fullBodies === 0, "Tree branches must expose compact record rows without article bodies");
    assert.match(treeUse.summary, /Scientific family|Scientific task|Learning paradigm|Domain/);
    assert.equal(treeUse.encyclopediaSelected, "true", "Tree article navigation must open the Encyclopedia tab");
    assert.ok(treeUse.openedArticle && treeUse.articleBodyLength > 1000, "Tree article navigation must open the full Encyclopedia article");
    const treeFilter = JSON.parse(await evaluate(`(async()=>{document.querySelector('#taxonomyTab').click();const filter=document.querySelector('#supportFilter');filter.value='unsupported';filter.dispatchEvent(new Event('change',{bubbles:true}));await new Promise(r=>setTimeout(r,80));document.querySelector('#taxonomyExpandAll').click();await new Promise(r=>setTimeout(r,100));const rows=[...document.querySelectorAll('#algorithmList .taxonomy-record-list li')];const statuses=rows.map(row=>row.querySelector('.status-pill')?.className||'');const colors=[];for(const theme of ['dark','light']){document.documentElement.dataset.theme=theme;const item=document.querySelector('#algorithmList .support-red');colors.push(item?getComputedStyle(item).color:'missing')}return JSON.stringify({rows:rows.length,green:statuses.filter(value=>value.includes('support-green')).length,red:statuses.filter(value=>value.includes('support-red')).length,colors})})()`));
    console.log(`Knowledge tree filter check (Edge): ${JSON.stringify(treeFilter)}`);
    assert.ok(treeFilter.rows > 0 && treeFilter.red > 0 && treeFilter.green === 0, "Tree View support filters must keep status semantics on compact records");
    assert.ok(treeFilter.colors.every((color) => color !== "missing"), "Tree status indicators must render in both themes");
    await evaluate(`(()=>{const filter=document.querySelector('#supportFilter');filter.value='all';filter.dispatchEvent(new Event('change',{bubbles:true}))})()`);

    const graphMeasurements = JSON.parse(await evaluate(`(async()=>{const longTasks=[];const observer=new PerformanceObserver(list=>longTasks.push(...list.getEntries().map(entry=>entry.duration)));observer.observe({type:'longtask'});const frame=()=>new Promise(resolve=>requestAnimationFrame(()=>resolve()));let start=performance.now();document.querySelector('#graphTab').click();const openSync=performance.now()-start;await frame();const initial={nodes:document.querySelectorAll('#taxonomyGraph .graph-node').length,edges:document.querySelectorAll('#taxonomyGraph .graph-edge').length};const childMutations=[];const mutationObserver=new MutationObserver(list=>childMutations.push(...list.filter(item=>item.type==='childList')));const svg=document.querySelector('#taxonomyGraph');mutationObserver.observe(svg,{subtree:true,childList:true,attributes:true,attributeFilter:['transform']});const oldCamera=svg.querySelector('.taxonomy-graph-camera').getAttribute('transform');document.querySelector('#graphZoomIn').click();await frame();const zoom={cameraChanged:svg.querySelector('.taxonomy-graph-camera').getAttribute('transform')!==oldCamera,childMutations:childMutations.length};const expansions=[];for(let i=0;i<80;i++){const candidate=[...document.querySelectorAll('#taxonomyGraph .graph-node[aria-expanded="false"]')].find(node=>node.dataset.graphNodeId!=='domain:machine-learning-knowledge-center');if(!candidate)break;start=performance.now();candidate.dispatchEvent(new MouseEvent('click',{bubbles:true}));expansions.push(performance.now()-start);await frame()}const expanded={nodes:document.querySelectorAll('#taxonomyGraph .graph-node').length,edges:document.querySelectorAll('#taxonomyGraph .graph-edge').length,status:document.querySelector('#graphStatus').textContent};const sorted=[...expansions].sort((a,b)=>a-b);const input=document.querySelector('#knowledgeSearch');let searchMutationAt=0;const searchObserver=new MutationObserver(()=>{searchMutationAt=performance.now()});searchObserver.observe(svg,{childList:true});start=performance.now();input.value='gradient';input.dispatchEvent(new Event('input',{bubbles:true}));await new Promise(resolve=>setTimeout(resolve,220));await frame();const searchSettledMs=performance.now()-start;const searchRenderAfterDebounceMs=Math.max(0,searchMutationAt-start-180);const searched={nodes:document.querySelectorAll('#taxonomyGraph .graph-node').length,edges:document.querySelectorAll('#taxonomyGraph .graph-edge').length};searchObserver.disconnect();mutationObserver.disconnect();observer.disconnect();return JSON.stringify({openSyncMs:openSync,expansionCount:expansions.length,maxExpansionMs:Math.max(...expansions),p95ExpansionMs:sorted[Math.floor(sorted.length*.95)],searchSettledMs,searchRenderAfterDebounceMs,initial,expanded,searched,zoom,longTasksMs:longTasks})})()`));
    console.log(`Knowledge graph Edge measurements: ${JSON.stringify(graphMeasurements)}`);
    assert.ok(graphMeasurements.expanded.nodes <= 160 && graphMeasurements.expanded.edges <= 480, "repeated large-branch expansion must remain within the visible graph bound");
    assert.equal(graphMeasurements.zoom.childMutations, 0, "zoom must update the camera without rebuilding SVG nodes");
    const panPoint = JSON.parse(await evaluate(`(()=>{const canvas=document.querySelector('#graphCanvas');canvas.scrollIntoView({block:'center'});const rect=canvas.getBoundingClientRect();window.__graphPanMutations=[];window.__graphPanObserver=new MutationObserver(items=>window.__graphPanMutations.push(...items.filter(item=>item.type==='childList')));window.__graphPanObserver.observe(document.querySelector('#taxonomyGraph'),{subtree:true,childList:true});return JSON.stringify({x:Math.floor(rect.right-24),y:Math.floor(rect.bottom-24),before:document.querySelector('#taxonomyGraph .taxonomy-graph-camera').getAttribute('transform')})})()`));
    await cdp("Input.dispatchMouseEvent", { type: "mousePressed", x: panPoint.x, y: panPoint.y, button: "left", buttons: 1, clickCount: 1 });
    await cdp("Input.dispatchMouseEvent", { type: "mouseMoved", x: panPoint.x + 28, y: panPoint.y + 18, button: "left", buttons: 1 });
    await cdp("Input.dispatchMouseEvent", { type: "mouseReleased", x: panPoint.x + 28, y: panPoint.y + 18, button: "left", buttons: 0, clickCount: 1 });
    const panResult = JSON.parse(await evaluate(`(async()=>{await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));window.__graphPanObserver.disconnect();return JSON.stringify({cameraChanged:document.querySelector('#taxonomyGraph .taxonomy-graph-camera').getAttribute('transform')!==${JSON.stringify(panPoint.before)},childMutations:window.__graphPanMutations.length})})()`));
    assert.ok(panResult.cameraChanged, "dragging the graph background must pan the graph camera");
    assert.equal(panResult.childMutations, 0, "pan must not recreate graph nodes and edges");
    const comparableGraph = JSON.parse(await evaluate(`(async()=>{const input=document.querySelector('#knowledgeSearch');input.value='';input.dispatchEvent(new Event('input',{bubbles:true}));await new Promise(r=>setTimeout(r,220));document.querySelector('#graphReset').click();const frame=()=>new Promise(r=>requestAnimationFrame(()=>r()));let start=performance.now();let expansions=0;for(let i=0;i<14;i++){const candidate=[...document.querySelectorAll('#taxonomyGraph .graph-node[aria-expanded="false"]')].find(node=>node.dataset.graphNodeId!=='domain:machine-learning-knowledge-center');if(!candidate)break;candidate.dispatchEvent(new MouseEvent('click',{bubbles:true}));expansions++;await frame()}const expanded={nodes:document.querySelectorAll('#taxonomyGraph .graph-node').length,edges:document.querySelectorAll('#taxonomyGraph .graph-edge').length};let mutationAt=0;const observer=new MutationObserver(()=>{mutationAt=performance.now()});observer.observe(document.querySelector('#taxonomyGraph'),{childList:true});start=performance.now();input.value='gradient';input.dispatchEvent(new Event('input',{bubbles:true}));await new Promise(r=>setTimeout(r,220));await frame();return JSON.stringify({expansions,expanded,search:{nodes:document.querySelectorAll('#taxonomyGraph .graph-node').length,edges:document.querySelectorAll('#taxonomyGraph .graph-edge').length,renderAfterDebounceMs:Math.max(0,mutationAt-start-180),settledMs:performance.now()-start}})})()`));
    console.log(`Knowledge graph comparable 14-expansion Edge measurements: ${JSON.stringify(comparableGraph)}`);
    assert.ok(comparableGraph.expanded.nodes <= 160 && comparableGraph.search.nodes <= 160);
    const graphArticle = JSON.parse(await evaluate(`(async()=>{const node=document.querySelector('#taxonomyGraph .graph-node[data-graph-node-id^="record:"]');if(!node)throw Error('No record node is available after graph search');node.dispatchEvent(new MouseEvent('click',{bubbles:true}));await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));const relations=document.querySelectorAll('#graphSelection .graph-relations li').length;const button=document.querySelector('#graphOpenArticle');button?.click();await new Promise(r=>setTimeout(r,120));return JSON.stringify({identity:node.dataset.graphNodeId,name:node.querySelector('title')?.textContent,relations,button:Boolean(button),encyclopediaSelected:document.querySelector('#encyclopediaTab').getAttribute('aria-selected'),openArticle:Boolean(document.querySelector('#encyclopediaList details.card[open]'))})})()`));
    assert.ok(graphArticle.relations > 0 && graphArticle.button, "selected graph nodes must expose documented relationships and full-article navigation");
    assert.equal(graphArticle.encyclopediaSelected, "true");
    assert.ok(graphArticle.openArticle, `Graph navigation must open an Encyclopedia article: ${JSON.stringify(graphArticle)}`);

    const treeRecordIdentities = JSON.parse(await evaluate(`(async()=>{document.querySelector('#taxonomyTab').click();document.querySelector('#taxonomyExpandAll').click();await new Promise(r=>setTimeout(r,100));return JSON.stringify([...document.querySelectorAll('#algorithmList [data-taxonomy-open-article]')].map(button=>button.dataset.taxonomyOpenArticle))})()`));
    const primaryPlacementCount = views.rootDetails.reduce((total, root) => total + root.count, 0);
    assert.equal(treeRecordIdentities.length, primaryPlacementCount, "tree records must account for every primary taxonomy placement");
    assert.equal(new Set(treeRecordIdentities).size, treeRecordIdentities.length, "each primary taxonomy placement must have one unique canonical identity");

    const searches = JSON.parse(await evaluate(`(async()=>{document.querySelector('#encyclopediaTab').click();const input=document.querySelector('#knowledgeSearch');input.value='logistic regression';input.dispatchEvent(new Event('input',{bubbles:true}));await new Promise(r=>setTimeout(r,450));const quick=Number(document.querySelectorAll('#encyclopediaList [data-algorithm-card],#encyclopediaList [data-encyclopedia-entry],#encyclopediaList .educational-entry').length);document.querySelector('#knowledgeSearchMode').value='full-text';document.querySelector('#knowledgeSearchMode').dispatchEvent(new Event('change',{bubbles:true}));input.value='closed-form';input.dispatchEvent(new Event('input',{bubbles:true}));await new Promise(r=>setTimeout(r,900));const fullText=Number(document.querySelectorAll('#encyclopediaList [data-algorithm-card],#encyclopediaList [data-encyclopedia-entry],#encyclopediaList .educational-entry').length);return JSON.stringify({quick,fullText})})()`));
    assert.ok(searches.quick > 0 && searches.fullText > 0, "Quick and Full-Text Search must render visible article results");

    const familySeparators = JSON.parse(await evaluate(`(async()=>{const input=document.querySelector('#knowledgeSearch');input.value='';input.dispatchEvent(new Event('input',{bubbles:true}));document.querySelector('#knowledgeSearchMode').value='quick';document.querySelector('#knowledgeSearchMode').dispatchEvent(new Event('change',{bubbles:true}));await new Promise(resolve=>setTimeout(resolve,300));document.documentElement.dataset.theme='dark';const hydrate=element=>{element.open=true;element.dispatchEvent(new Event('toggle'))};const domain=document.querySelector('#encyclopediaList .knowledge-domain');hydrate(domain);const paradigm=domain.querySelector('.knowledge-paradigm');hydrate(paradigm);const category=[...paradigm.querySelectorAll('.knowledge-category')].find(item=>item.querySelectorAll(':scope > .knowledge-category-content > .knowledge-family').length>1)||paradigm.querySelector('.knowledge-category');hydrate(category);const families=[...category.querySelectorAll(':scope > .knowledge-category-content > .knowledge-family')];if(families.length<2)throw Error('Expected sibling scientific families in Encyclopedia');const first=families[0],second=families[1];first.open=false;second.open=false;const collapsed={border:getComputedStyle(second).borderTopWidth,color:getComputedStyle(second).borderTopColor};const apiCount=()=>performance.getEntriesByType('resource').filter(item=>item.name.includes('/api/')).length;const beforeRequests=apiCount();hydrate(first);const child=first.querySelector(':scope > .knowledge-family-overview,:scope > .knowledge-estimators,:scope > .educational-list,:scope > .taxonomy-options');const open={first:first.open,second:second.open,contentIndent:child?getComputedStyle(child).marginLeft:'missing'};const themeColors={};for(const theme of ['dark','light']){document.documentElement.dataset.theme=theme;themeColors[theme]=getComputedStyle(second).borderTopColor}return JSON.stringify({collapsed,open,themeColors,requestsBefore:beforeRequests,requestsAfter:apiCount()})})()`));
    assert.equal(familySeparators.collapsed.border, "1px", "adjacent families must retain a subtle separator while collapsed");
    assert.ok(familySeparators.open.first && !familySeparators.open.second, "opening one family must preserve the sibling's collapsed state");
    assert.equal(familySeparators.open.contentIndent, "8px", "expanded explanatory content must sit inside its family boundary");
    assert.notEqual(familySeparators.themeColors.dark, "rgba(0, 0, 0, 0)");
    assert.notEqual(familySeparators.themeColors.light, "rgba(0, 0, 0, 0)");
    assert.equal(familySeparators.requestsAfter, familySeparators.requestsBefore, "family expansion and styling must not add HTTP requests");
    const familyLayoutChecks = [];
    for (const width of [1440, 390]) {
      await cdp("Emulation.setDeviceMetricsOverride", { width, height: 900, deviceScaleFactor: 1, mobile: width <= 600 });
      const layout = JSON.parse(await evaluate(`(()=>{const families=[...document.querySelectorAll('#encyclopediaList .knowledge-category-content > .knowledge-family')];return JSON.stringify({scroll:document.documentElement.scrollWidth,border:families[1]?getComputedStyle(families[1]).borderTopWidth:'missing'})})()`));
      assert.ok(layout.scroll <= width + 1, `Encyclopedia must not overflow horizontally at ${width}px`);
      assert.equal(layout.border, "1px", `family separator must remain visible at ${width}px`);
      familyLayoutChecks.push({ width, ...layout });
    }
    await cdp("Emulation.clearDeviceMetricsOverride");
    console.log(`Encyclopedia family separator Edge checks: ${JSON.stringify(familyLayoutChecks)}`);

    const themes = JSON.parse(await evaluate(`(()=>{const selectors=['.support-green','.support-amber','.support-red','.support-gray'];const colors={};for(const theme of ['dark','light']){document.documentElement.dataset.theme=theme;colors[theme]=selectors.map(selector=>getComputedStyle(document.querySelector('.status-legend '+selector)).backgroundColor)}return JSON.stringify(colors)})()`));
    assert.equal(themes.dark.length, 4); assert.equal(themes.light.length, 4);
    assert.ok(themes.dark.every((color) => color !== "rgba(0, 0, 0, 0)"), "dark theme must color every semantic status");
    assert.ok(themes.light.every((color) => color !== "rgba(0, 0, 0, 0)"), "light theme must color every semantic status");
    assert.equal(new Set(themes.dark).size, 4, "dark theme must distinguish all four semantic statuses");
    assert.equal(new Set(themes.light).size, 4, "light theme must distinguish all four semantic statuses");
    const deprecated = JSON.parse(await evaluate(`(async()=>{document.documentElement.dataset.theme='dark';document.querySelector('#taxonomyTab').click();document.querySelector('#encyclopediaTab').click();const input=document.querySelector('#knowledgeSearch');input.value='LogisticRegression liblinear solver deprecated';input.dispatchEvent(new Event('input',{bubbles:true}));await new Promise(r=>setTimeout(r,500));const item=document.querySelector('#encyclopediaList .support-gray');const colors=[];for(const theme of ['dark','light']){document.documentElement.dataset.theme=theme;colors.push(item?getComputedStyle(item).color:'missing')}return JSON.stringify({found:Boolean(item),colors})})()`));
    assert.ok(deprecated.found, "a real deprecated Knowledge Center entry must retain its gray status indicator");
    assert.ok(deprecated.colors.every((color) => color !== "missing"), "deprecated entry status must render in dark and light themes");

    await evaluate(`(()=>{const input=document.querySelector('#knowledgeSearch');input.value='';input.dispatchEvent(new Event('input',{bubbles:true}));document.querySelector('#supportFilter').value='all';document.querySelector('#supportFilter').dispatchEvent(new Event('change',{bubbles:true}));document.querySelector('#taxonomyTab').click()})()`);
    await wait(250);
    await evaluate(`document.querySelector('#taxonomyExpandAll').click()`);
    const knowledgeLayouts = [];
    for (const width of [1440, 390, 320]) {
      await cdp("Emulation.setDeviceMetricsOverride", { width, height: 900, deviceScaleFactor: 1, mobile: width <= 600 });
      await wait(100);
      const layout = JSON.parse(await evaluate(`(()=>{const panel=document.querySelector('#algorithmSection');const graph=document.querySelector('#graphSection');document.querySelector('#graphTab').click();document.querySelector('#graphReset').click();const controls=[...document.querySelectorAll('.taxonomy-graph-controls button')].filter(item=>!item.hidden).map(item=>item.getBoundingClientRect());const overlap=controls.some((a,index)=>controls.slice(index+1).some(b=>a.left<b.right&&a.right>b.left&&a.top<b.bottom&&a.bottom>b.top));document.querySelector('#taxonomyTab').click();return JSON.stringify({width:innerWidth,scroll:document.documentElement.scrollWidth,tree:!panel.hidden,graphControls:controls.length,overlap,recordRows:document.querySelectorAll('#algorithmList .taxonomy-record-list li').length})})()`));
      assert.ok(layout.scroll <= width + 1, `Knowledge Center views must not overflow horizontally at ${width}px`);
      assert.ok(layout.graphControls >= 4 && !layout.overlap, `Graph controls must remain readable and non-overlapping at ${width}px`);
      knowledgeLayouts.push(layout);
    }
    console.log(`Knowledge Center Tree/Graph responsive Edge checks: ${JSON.stringify(knowledgeLayouts)}`);
    await cdp("Emulation.clearDeviceMetricsOverride");

    const resourceLayouts = [];
    for (const path of ["library-directory.html", "hyperparameter-optimization.html", "mathematical-foundations.html", "interactive-demonstrations.html", "dataset-tutorials.html", "advanced-methods.html"]) {
      await cdp("Page.navigate", { url: `${base}/${path}` });
      await waitFor(async () => evaluate(`location.pathname.endsWith(${JSON.stringify(path)})&&Boolean(document.querySelector('main[data-resource-page] #resourceSearch, main[data-resource-page] #resourceContent'))`), `${path} did not render a resource page`);
      await waitFor(async () => evaluate(`Boolean(document.querySelector('#resourceStatus')?.textContent)&&!/(loading|searching)/i.test(document.querySelector('#resourceStatus').textContent)`), `${path} did not finish rendering its local catalog`);
      for (const width of [1440, 768, 390, 320]) {
        await cdp("Emulation.setDeviceMetricsOverride", { width, height: 900, deviceScaleFactor: 1, mobile: width <= 600 });
        await wait(100);
        const layout = JSON.parse(await evaluate(`(()=>{const filter=document.querySelector('.library-filters,.optimization-filters');const rows=new Map();for(const child of filter?.children||[]){const top=Math.round(child.getBoundingClientRect().top);rows.set(top,(rows.get(top)||0)+1)}return JSON.stringify({width:innerWidth,scroll:document.documentElement.scrollWidth,search:document.querySelector('#resourceSearch')?.getBoundingClientRect().width||0,filters:rows.size?Math.max(...rows.values()):0,status:document.querySelector('#resourceStatus')?.textContent||''})})()`));
        assert.ok(layout.scroll <= width + 1, `${path} must not overflow horizontally at ${width}px`);
        assert.ok(layout.search >= width * 0.75, `${path} search must use the available width at ${width}px`);
        assert.ok(layout.status && !/loading/i.test(layout.status), `${path} must render its local resource content`);
        if (path === "library-directory.html" && width === 1440) assert.equal(layout.filters, 5, "Library filters must use five columns on desktop screens");
        if (path === "library-directory.html" && width <= 600) assert.equal(layout.filters, 1, "Library filters must stack on narrow screens");
        if (path === "library-directory.html" && width === 768) assert.equal(layout.filters, 3, "Library filters must use three columns on tablet screens");
        resourceLayouts.push({ path, width, searchWidth: layout.search, filters: layout.filters });
      }
      if (path === "library-directory.html") {
        const librarySearch = JSON.parse(await evaluate(`(async()=>{const input=document.querySelector('#resourceSearch');input.value='scikit-learn';input.dispatchEvent(new Event('input',{bubbles:true}));await new Promise(r=>setTimeout(r,250));return JSON.stringify({count:document.querySelectorAll('#resourceContent .library-card').length,status:document.querySelector('#resourceStatus')?.textContent})})()`));
        assert.ok(librarySearch.count > 0, "Library Directory Quick Search must render matching references");
      }
    }
    assert.equal(resourceLayouts.length, 24, "all six resource pages must be checked at four viewport widths");
    await cdp("Emulation.clearDeviceMetricsOverride");

    await cdp("Network.setBlockedURLs", { urls: ["*://*/api/algorithms*"] });
    await evaluate("sessionStorage.clear()");
    await cdp("Page.navigate", { url: `${base}/knowledge-center.html?offline-check=1` });
    await wait(1200);
    const offline = JSON.parse(await evaluate(`JSON.stringify({status:document.querySelector('#coverageStatus')?.textContent,notice:document.querySelector('#catalogNotice')?.textContent,domains:document.querySelectorAll('#encyclopediaList .knowledge-domain').length})`));
    assert.ok(offline.domains > 0, "Educational content must remain visible when discovery fails");
    assert.match(offline.notice, /could not be loaded/i, "Discovery failure must be explained");
    assert.equal(exceptions.length, 0, `Browser runtime exceptions: ${exceptions.join(" | ")}`);
  } finally {
    try { socket?.close(); } catch { /* already closed */ }
    try { browser?.kill(); } catch { /* already exited */ }
    try { server.kill(); } catch { /* already exited */ }
    try { rmSync(profile, { recursive: true, force: true }); } catch { /* best-effort cleanup of the generated test profile */ }
  }
});
