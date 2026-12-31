// 右侧边栏的每步教程：截图上的序号与下方步骤一一对应，点击截图可新标签页看大图。
window.TUTORIAL = {
  load: `
<p><strong>目标：</strong>把视频或已有帧序列导入项目。</p>
<a href="/tutorial/zh/img/01_load.png" target="_blank" title="点击查看大图"><img class="tut-img" src="/tutorial/zh/img/01_load.png" alt="加载视频"></a>
<h4>主要流程</h4>
<ol>
<li><strong>视频文件</strong>：填 <code>videos/demo_3mice.mp4</code> 或任意绝对路径。</li>
<li>或点 <code>浏览…</code> 从 <code>videos/</code> 里直接选（自带官方 demo 素材）。</li>
<li><strong>角色</strong>选 <code>train</code>（训练与推理默认共用同一批视频）。</li>
<li>点 <code>导入并抽帧</code>；fps、并行数留空表示自动。</li>
</ol>
<h4>可选</h4>
<ul>
<li>已有帧目录用「从图片文件夹导入」（<code>00000.png</code> 顺序帧，JPG 自动转 PNG）。</li>
<li>已有训练好的权重：用「导入已有 ckpt」跳过第 4 步训练。</li>
</ul>`,
  segment: `
<p><strong>目标：</strong>为每只动物生成分割 mask。</p>
<a href="/tutorial/zh/img/02_segment.png" target="_blank" title="点击查看大图"><img class="tut-img" src="/tutorial/zh/img/02_segment.png" alt="首次分割"></a>
<h4>主要流程</h4>
<ol>
<li>顶部「视频」下拉选择要处理的视频。</li>
<li>点 <code>自动分割</code>：自动挑播种帧并写入所有个体的种子点。</li>
<li>看画布上的种子点是否落在每只动物身上（图中跳到标注帧 561，三只小鼠各一组点）。</li>
<li>选 GPU（默认即可）。</li>
<li>点 <code>▶ 运行分割</code>，等进度条走完。</li>
<li>点 <code>🔍 分割预览</code> 抽查结果（可选）。</li>
</ol>
<h4>可选 · 手动标点代替自动分割</h4>
<ul>
<li>点 <code>➕ 新增 ID</code>，选中 ID 后在动物身上单击加点，每个 ID 都要有。</li>
<li><code>←</code>/<code>→</code> 翻帧，<code>Delete</code> 删点，<code>1–9</code> 切 ID，<code>Ctrl+S</code> 保存。</li>
<li>同一套种子点只能位于一帧，多帧有点时先 <code>清空其它帧</code>。</li>
</ul>`,
  refineSeg: `
<p><strong>可选步骤：</strong>只有分割出现漏割或多割时才需要；分割没问题可直接跳过，进入第 4 步训练。</p>
<a href="/tutorial/zh/img/03_refineSeg.png" target="_blank" title="点击查看大图"><img class="tut-img" src="/tutorial/zh/img/03_refineSeg.png" alt="分割修正（可选）"></a>
<h4>主要流程（可选）</h4>
<ol>
<li>选择视频。</li>
<li>拖动底部进度条（或按 <code>←</code>/<code>→</code>）找到分割错误的帧。</li>
<li>选 <code>正点（目标身上）</code> 补漏割，<code>负点（误检区域）</code> 去多割。</li>
<li>在下方画布上点击要修正的位置落点。</li>
<li>有新修正时先点 <code>💾 保存全部</code>，再点 <code>⚡ 用修正点重跑分割</code>。</li>
</ol>
<p><strong>两种点的区别：</strong>正点告诉模型「这里还有目标」，负点告诉模型「这里是背景、不是目标」。漏割补正点，粘连或多割补负点，一两下通常就够。</p>
<h4>可选</h4>
<ul>
<li><code>🔍 查看分割结果</code> 只是可选的快速定位方式；已修正帧里的 <code>✕</code> 可撤销该帧修正。</li>
<li>修正只影响首个修正帧及其之后，之前的帧保持原样。</li>
<li>若已跑过后续步骤，改完需重新 prepare / train / infer。</li>
</ul>`,
  train: `
<p><strong>目标：</strong>训练关键点匹配模型。</p>
<a href="/tutorial/zh/img/04_train.png" target="_blank" title="点击查看大图"><img class="tut-img" src="/tutorial/zh/img/04_train.png" alt="训练匹配器"></a>
<h4>主要流程</h4>
<ol>
<li>勾选 GPU（多卡会走 DDP 训练）。</li>
<li>点 <code>▶ 运行</code>：数据准备与训练会自动按顺序执行。</li>
<li>下方「训练曲线」可刷新查看 loss；曲线只用于观察，不影响流程。</li>
</ol>
<h4>可选</h4>
<ul>
<li>想接着已有权重继续训练、或调整轮数/batch，在设置页改，平时保持默认即可。</li>
</ul>`,
  infer: `
<p><strong>目标：</strong>得到每帧每只动物的关键点坐标。</p>
<a href="/tutorial/zh/img/05_infer.png" target="_blank" title="点击查看大图"><img class="tut-img" src="/tutorial/zh/img/05_infer.png" alt="关键点推理"></a>
<h4>主要流程（单模板，默认）</h4>
<ol>
<li>选择视频。</li>
<li>保持默认「标注单只动物」：在动物身上依次点出各关键点；单模板不需要选 ID，点会自动记录为模板。</li>
<li>点 <code>💾 保存</code>（或按 <code>Ctrl+S</code>）写入模板点。</li>
<li>点 <code>▶ 运行单模板推理</code>，结束后自动做遮挡检测。</li>
</ol>
<h4>可选 · 多模板</h4>
<ul>
<li>切到 <code>标注全部动物</code>，给每只动物分别标 anchor 点，再点 <code>▶ 运行多模板推理</code>；个体差异大时更稳。</li>
<li><code>←</code>/<code>→</code> 翻帧；点错可 <code>Delete</code> 删除后重打。</li>
</ul>`,
  results: `
<p><strong>目标：</strong>把预测轨迹渲染成可播放的视频。</p>
<a href="/tutorial/zh/img/06_results.png" target="_blank" title="点击查看大图"><img class="tut-img" src="/tutorial/zh/img/06_results.png" alt="结果与渲染"></a>
<h4>主要流程</h4>
<ol>
<li>在「轨迹视频（所有 ID）」里选择视频。</li>
<li><code>轨迹保留</code> 默认「仅当前点」。</li>
<li>选择 <code>fps</code>（10/15/20/30）。</li>
<li><code>点大小</code>：点半径 = 该值 + 6 像素（默认 3，范围 1–20），拖尾线宽也会随之变化。</li>
<li>点 <code>生成视频</code>。</li>
<li>渲染完成后在页面播放，或点 <code>下载 mp4</code> 保存到本地。</li>
</ol>
<h4>可选</h4>
<ul>
<li>轨迹保留改成 10/15/30/60 帧可看到拖尾，便于观察运动轨迹。</li>
<li>上方「预测预览」可按帧查看预测点。</li>
</ul>`,
  refinePred: `
<p><strong>可选步骤：</strong>只有预测轨迹有明显错误时才需要；预测准确可直接用第 6 步的视频，无需手动修正。</p>
<a href="/tutorial/zh/img/07_refinePred.png" target="_blank" title="点击查看大图"><img class="tut-img" src="/tutorial/zh/img/07_refinePred.png" alt="预测修正（可选）"></a>
<h4>主要流程（可选）</h4>
<ol>
<li>选择视频。</li>
<li>拖底部进度条（或按 <code>←</code>/<code>→</code>）找到预测错误的帧。</li>
<li>在画布上点击选中最近的点，再拖拽到正确位置。</li>
<li>点 <code>💾 保存修正</code>，再回到第 6 步重新 <code>生成视频</code> 确认效果。</li>
</ol>
<h4>可选</h4>
<ul>
<li>预测点只能移动，不能增删；要补点请重跑推理或改分割。</li>
<li><code>↺ 还原预测</code> 可撤销修正；<code>⬇ 下载轨迹文件</code> 可导出坐标文本。</li>
</ul>`,
  settings: `
<p><strong>目标：</strong>调整流水线参数，一般保持默认即可。</p>
<a href="/tutorial/zh/img/08_settings.png" target="_blank" title="点击查看大图"><img class="tut-img" src="/tutorial/zh/img/08_settings.png" alt="流水线参数"></a>
<h4>常用项</h4>
<ol>
<li><strong>流水线参数</strong>：训练轮数、batch_size、GPU 数量、推理遮挡检测、搜索半径等。</li>
<li>改完点 <code>保存配置</code>，后续运行的阶段才会使用新参数。</li>
</ol>`,
};
