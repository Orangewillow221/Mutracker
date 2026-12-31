// Per-step guide shown in the right-hand sidebar. Numbers on the screenshots match the steps below.
// Click any screenshot to open it full size in a new tab.
window.TUTORIAL = {
  load: `
<p><strong>Goal:</strong> register a video or an existing frame sequence in the project.</p>
<a href="/tutorial/en/img/01_load.png" target="_blank" title="Click to view full size"><img class="tut-img" src="/tutorial/en/img/01_load.png" alt="Load video"></a>
<h4>Main flow</h4>
<ol>
<li><strong>Video file</strong>: enter a path such as <code>videos/demo_3mice.mp4</code> (an absolute path also works).</li>
<li>Or click <code>Browse…</code> to pick a video from the <code>videos/</code> inbox (the official demo clip ships there).</li>
<li>Keep <strong>Role</strong> as <code>train</code> (training and inference share the same video list by default).</li>
<li>Click <code>Import &amp; extract</code>; leave fps and workers empty for automatic values.</li>
</ol>
<h4>Optional</h4>
<ul>
<li>Existing frame folder: use "Import from an image folder" (<code>00000.png</code> style, JPG converted automatically).</li>
<li>Already have weights? Use "Import an existing ckpt" to skip Step 4 training.</li>
</ul>`,
  segment: `
<p><strong>Goal:</strong> produce a segmentation mask for every animal.</p>
<a href="/tutorial/en/img/02_segment.png" target="_blank" title="Click to view full size"><img class="tut-img" src="/tutorial/en/img/02_segment.png" alt="Segment"></a>
<h4>Main flow</h4>
<ol>
<li>Pick the video in the <strong>Video</strong> dropdown at the top.</li>
<li>Click <code>Auto-segment</code>: it picks the seed frame automatically and writes seed points for all IDs.</li>
<li>Check that the seed points land on each animal in the canvas (the screenshot jumps to annotated frame 561; all three mice have points).</li>
<li>Choose the <strong>GPU</strong> (the default is fine).</li>
<li>Click <code>▶ Run segmentation</code> and wait for the progress bar to finish.</li>
<li>Click <code>🔍 Preview masks</code> to spot-check the result (optional).</li>
</ol>
<h4>Optional · manual seeding instead of auto</h4>
<ul>
<li>Click <code>➕ Add ID</code>, select the ID, then click on the animal to add points; every ID needs its own points.</li>
<li><code>←</code>/<code>→</code> change frame, <code>Delete</code> removes a point, <code>1–9</code> switch ID, <code>Ctrl+S</code> saves.</li>
<li>Seed points can only live on one frame: if several frames have points, click <code>Clear other frames</code> first.</li>
</ul>`,
  refineSeg: `
<p><strong>Optional step:</strong> only needed when segmentation has missed or extra regions. If the masks look fine, skip straight to Step 4.</p>
<a href="/tutorial/en/img/03_refineSeg.png" target="_blank" title="Click to view full size"><img class="tut-img" src="/tutorial/en/img/03_refineSeg.png" alt="Fix masks (optional)"></a>
<h4>Main flow (optional)</h4>
<ol>
<li>Select the video.</li>
<li>Drag the bottom slider (or press <code>←</code>/<code>→</code>) to find a frame with a segmentation error.</li>
<li>Choose <code>Positive (on target)</code> to fix missed regions, or <code>Negative (false positive)</code> to remove extra regions.</li>
<li>Click on the canvas at the spot to correct.</li>
<li>If there are new corrections, click <code>💾 Save all</code> first, then click <code>⚡ Rerun segmentation with corrections</code>.</li>
</ol>
<p><strong>What the two points mean:</strong> a positive point says "the animal is also here"; a negative point says "this area is background, not the animal". Add positive points for missed parts, negative points for merged or extra regions — one or two are usually enough.</p>
<h4>Optional</h4>
<ul>
<li><code>🔍 View segmentation</code> is a quick way to locate bad frames; <code>✕</code> reverts the correction on a frame.</li>
<li>Corrections apply from the first corrected frame onward; earlier frames stay untouched.</li>
<li>If later stages already ran, re-run prepare / train / infer afterwards.</li>
</ul>`,
  train: `
<p><strong>Goal:</strong> train the keypoint matcher.</p>
<a href="/tutorial/en/img/04_train.png" target="_blank" title="Click to view full size"><img class="tut-img" src="/tutorial/en/img/04_train.png" alt="Train matcher"></a>
<h4>Main flow</h4>
<ol>
<li>Select the <strong>GPU</strong> (multiple GPUs use DDP training).</li>
<li>Click <code>▶ Run</code>: dataset preparation and training run automatically in order.</li>
<li><code>Training curves</code> can be refreshed to watch the loss — for observation only.</li>
</ol>
<h4>Optional</h4>
<ul>
<li>To continue from existing weights or change epochs / batch size, use the Settings page. Defaults are fine for normal runs.</li>
</ul>`,
  infer: `
<p><strong>Goal:</strong> get keypoint coordinates for every animal in every frame.</p>
<a href="/tutorial/en/img/05_infer.png" target="_blank" title="Click to view full size"><img class="tut-img" src="/tutorial/en/img/05_infer.png" alt="Infer keypoints"></a>
<h4>Main flow (single template, default)</h4>
<ol>
<li>Select the video.</li>
<li>Keep the default <code>Label one animal</code>: click each keypoint on an animal in order; points become the shared template, no ID selection needed.</li>
<li>Click <code>💾 Save</code> (or press <code>Ctrl+S</code>) to store the template points.</li>
<li>Click <code>▶ Run single-template inference</code>; occlusion detection runs automatically afterwards.</li>
</ol>
<h4>Optional · multi-template</h4>
<ul>
<li>Switch to <code>Label all animals</code>, label anchor points per animal, then click <code>▶ Run multi-template inference</code>; more robust when individuals differ a lot.</li>
<li><code>←</code>/<code>→</code> change frame; <code>Delete</code> removes a wrong point before re-adding it.</li>
</ul>`,
  results: `
<p><strong>Goal:</strong> render the predicted tracks into a playable video.</p>
<a href="/tutorial/en/img/06_results.png" target="_blank" title="Click to view full size"><img class="tut-img" src="/tutorial/en/img/06_results.png" alt="Results and render"></a>
<h4>Main flow</h4>
<ol>
<li>Under <strong>Track video (all IDs)</strong>, select the video.</li>
<li><code>Trail length</code> defaults to <code>Current point only</code>.</li>
<li>Choose <code>fps</code> (10/15/20/30).</li>
<li><code>Point size</code>: point radius = value + 6 px (default 3, range 1–20); it also scales the trail line width.</li>
<li>Click <code>Generate video</code>.</li>
<li>Play it in the page, or click <code>Download mp4</code> to save it locally.</li>
</ol>
<h4>Optional</h4>
<ul>
<li>Set trail length to 10/15/30/60 frames to draw motion trails.</li>
<li>The <strong>Prediction preview</strong> above lets you browse predicted points frame by frame.</li>
</ul>`,
  refinePred: `
<p><strong>Optional step:</strong> only needed when predicted tracks are clearly wrong. If the predictions look good, render the video in Step 6 and you are done.</p>
<a href="/tutorial/en/img/07_refinePred.png" target="_blank" title="Click to view full size"><img class="tut-img" src="/tutorial/en/img/07_refinePred.png" alt="Fix tracks (optional)"></a>
<h4>Main flow (optional)</h4>
<ol>
<li>Select the video.</li>
<li>Drag the bottom slider (or press <code>←</code>/<code>→</code>) to find a frame with a wrong prediction.</li>
<li>Click a point on the canvas to select it, then drag it to the correct position.</li>
<li>Click <code>💾 Save corrections</code>, then go back to Step 6 and <code>Generate video</code> again to verify.</li>
</ol>
<h4>Optional</h4>
<ul>
<li>Predicted points can only be moved, not added or deleted; to add points, re-run inference.</li>
<li><code>↺ Restore predictions</code> undoes the corrections; <code>⬇ Download tracks</code> exports the coordinate text.</li>
</ul>`,
  settings: `
<p><strong>Goal:</strong> tune pipeline parameters — the defaults are fine for most runs.</p>
<a href="/tutorial/en/img/08_settings.png" target="_blank" title="Click to view full size"><img class="tut-img" src="/tutorial/en/img/08_settings.png" alt="Pipeline settings"></a>
<h4>Common items</h4>
<ol>
<li><strong>Pipeline settings</strong>: training epochs, batch_size, GPU count, inference occlusion check, search radius, etc.</li>
<li>Click <code>Save config</code> after editing; later stages then use the new values.</li>
</ol>`,
};
