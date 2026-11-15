/**
 * Render the repository's verified Review 2 workflow as a slide-sized diagram.
 *
 * This document-authoring script creates a new SVG and transparent PNG; it does
 * not modify simulator code, policy behavior, checkpoints, or experiment data.
 * Its three columns distinguish clean policy development, frozen matched
 * evaluation, and derived data/evidence. A separate dashed row marks future
 * labels, final partitions/windows, learned defense and held-out evaluation.
 * Arrows describe data/workflow dependencies, not Python imports or invocation
 * order inside calibration.py. Module captions identify the implementation.
 *
 * Inputs: manually source-checked labels below and the bundled Sharp renderer.
 * Outputs: a 2400x1030 SVG, matching RGBA PNG with transparent whitespace, and a
 * white-background QA preview in this directory. Coordinates use SVG pixels;
 * all opaque content is deliberate (text, strokes, and component interiors).
 * Run `node output/review2/assets/build_repository_architecture.cjs` from the
 * repository root. The renderer is document tooling, not a project dependency.
 */
const fs = require('node:fs');
const path = require('node:path');
const {createRequire} = require('node:module');
const bundled = createRequire('/home/aaryatedla/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/package.json');
const sharp = bundled('sharp');
const out = __dirname;
const W = 2400, H = 1030;
const ink = '#202b32', muted = '#59676d', teal = '#23aaa9', orange = '#c57832';
const parts = [];

/** Escape fixed labels for XML; no markup is accepted in component text. */
function escape(s) { return s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;'); }
/** Place one label with explicit baseline and a consistent sans-serif family. */
function text(x,y,s,size=27,weight=400,color=ink,extra='') {
  parts.push(`<text x="${x}" y="${y}" font-size="${size}" font-weight="${weight}" fill="${color}" ${extra}>${escape(s)}</text>`);
}
/** Draw a box; titles, details and filenames have separate fixed baselines. */
function box(x,y,title,l1,l2,file,w=710,h=145,planned=false) {
  parts.push(`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="7" fill="white" stroke="${planned?orange:teal}" stroke-width="2.5" ${planned?'stroke-dasharray="10 7"':''}/>`);
  text(x+23,y+39,title,33,650);
  text(x+23,y+78,l1,27);
  if(l2) text(x+23,y+111,l2,27);
  if(file) text(x+23,y+134,file,22,400,muted);
}
/** Orthogonal directional connector. Dashed connectors mark future work only. */
function arrow(d,planned=false) {
  parts.push(`<path d="${d}" fill="none" stroke="${planned?orange:ink}" stroke-width="2.4" stroke-linejoin="round" marker-end="url(#${planned?'future':'arrow'})" ${planned?'stroke-dasharray="9 7"':''}/>`);
}

text(W/2,39,'CLI + versioned JSON configurations + seeds',25,400,muted,'text-anchor="middle"');
for (const [x,s] of [[30,'1  CLEAN POLICY DEVELOPMENT'],[845,'2  MATCHED POLICY EVALUATION'],[1660,'3  DATA AND EVIDENCE']]) {
  text(x,100,s,31,650);
  parts.push(`<line x1="${x}" y1="116" x2="${x+710}" y2="116" stroke="${teal}" stroke-width="2"/>`);
}

box(30,145,'Clean shared-PPO training','Simulator ↔ SB3 VecEnv ↔ shared PPO','Shared delivery reward; local critic','training.py · ppo_adapter.py');
box(30,335,'Separately trained input modes','Full input / separate no-pheromone model','18 entries masked during training + evaluation','observations.py');
box(30,525,'Phase 2A calibration','Full / no-pheromone / random; three seeds','Checkpoints, manifests and paired reports','calibration.py');
arrow('M385 290 V335'); arrow('M385 480 V525');

box(845,145,'Frozen full-PPO checkpoints','Clean / injection disabled / attacked','Same frozen policy, maps and action seeds','phase2b.py');
box(845,335,'Local action controller','58-D local input → PPO → action','12 history features logged; optional timeout*','evaluation.py · defense.py');
box(845,525,'Grid simulator + bounded injector','Move → collect → deposit → inject → evaporate','Nonnegative false food at occupied cells','environment.py · attacks.py');
arrow('M1200 290 V335'); arrow('M1200 480 V525');
text(1217,509,'actions',21,400,muted);
arrow('M740 598 H790 V217 H845');
text(776,454,'full checkpoints',21,400,muted,'transform="rotate(-90 776 454)"');
// The controller receives only the next local view, never privileged audit truth.
arrow('M1555 576 H1582 V407 H1555');
text(1571,553,'next local view',20,400,muted,'transform="rotate(-90 1571 553)"');

box(1660,145,'Trajectory logs + paired metrics','Local transitions + privileged audit records','Team/honest delivery; injection accounting','evaluation.py · phase2b.py');
box(1660,335,'Validated development corpus','model_observable/  |  audit/','Complete related episodes stay grouped','phase2b_corpus.py');
box(1660,525,'Agent-step CSV + schema','58 observations + 12 history input columns','Provenance/outcomes are not default inputs','phase2b_dataset.py');
arrow('M1555 617 H1620 V217 H1660');
text(1607,432,'episode records',21,400,muted,'transform="rotate(-90 1607 432)"');
arrow('M2015 290 V335'); arrow('M2015 480 V525');
text(2033,509,'local records only',21,400,muted);

// Existing grouping is development-only; final partitions and windows are future.
text(30,765,'PLANNED WORK',30,650,orange);
arrow('M2015 670 V715 H700 V800',true);
text(1200,704,'future data preparation',21,400,muted,'text-anchor="middle"');
// A distinct audit-only branch may supply future targets, never input columns.
arrow('M2370 423 H2385 V748 H500 V800',true);
text(1545,774,'offline audit → label targets',21,400,muted,'text-anchor="middle"');
box(30,800,'Exposure labels + grouped splits','Temporal windows only after grouping','','',710,112,true);
box(845,800,'Local detector + mitigation','Local sensing, history and own progress','','',710,112,true);
box(1660,800,'Held-out baseline evaluation','Attack loss • clean cost • false alarms','','',710,112,true);
arrow('M740 856 H845',true); arrow('M1555 856 H1660',true);
text(30,958,'* Timeout is an implemented optional baseline in separate comparisons; Phase 2B triplets use no defense.',25,400,muted);
text(30,998,'Privileged audit truth is offline-only. Revised attack calibration, labels, final splits/windows and learned defense remain pending.',25,400,muted);

const head = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="Carlito, Calibri, Arial, sans-serif"><defs><marker id="arrow" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto" markerUnits="userSpaceOnUse"><path d="M0 0 L9 4.5 L0 9Z" fill="${ink}"/></marker><marker id="future" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto" markerUnits="userSpaceOnUse"><path d="M0 0 L9 4.5 L0 9Z" fill="${orange}"/></marker></defs>`;
const svg = head + parts.join('\n') + '</svg>';

/** Render both the real transparent deliverable and a separate QA-only view. */
async function main() {
  fs.writeFileSync(path.join(out,'review2-repository-architecture-v2.svg'),svg);
  await sharp(Buffer.from(svg)).png().toFile(path.join(out,'review2-repository-architecture-v2.png'));
  const preview = head + `<rect width="${W}" height="${H}" fill="white"/>` + parts.join('\n') + '</svg>';
  await sharp(Buffer.from(preview)).png().toFile(path.join(out,'review2-repository-architecture-v2-preview.png'));
  console.log('Rendered new repository architecture: transparent PNG + editable SVG + QA preview.');
}
main().catch(e=>{console.error(e);process.exitCode=1;});
