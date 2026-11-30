# μTracker 介绍网站（`docs/`）开发文档（交接版）

> 本文档面向上手维护介绍站的另一个 agent/开发者。只涉及 `docs/` 下的静态站点，不涉及 `tap_web/` 网页应用（那部分见 [gui-web.md](gui-web.md)）。
>
> 最后核对时间：2026-11-30。所有路径以本机为准：仓库 `/mnt/vdc1/zichen_liu/trackanypoint`，站点源码 `docs/`。

---

## 0. 交接摘要（先读这一节）

- **站点是什么**：论文/项目主页（品牌名 **μTracker**），介绍「单帧提示的多动物关键点跟踪」，含 Abstract、Demos、Usage、Method、Results、Citation，以及 Tutorial / Datasets / Approach 三个子页。
- **技术栈**：Jekyll（GitHub Pages 的 `github-pages` gem），kramdown + SCSS + 原生 JS。**没有 Node 构建、没有前端框架、没有 CI workflow**。
- **部署模型**：预期通过 GitHub Pages 发布，源为仓库 `main` 分支的 `docs/` 目录，站点地址配置为 `https://liuzichen221.github.io/TrackAnypoint`。
- **当前线上状态：不可用**。`https://liuzichen221.github.io/TrackAnypoint/` 返回 GitHub 的 404「Site not found」，`https://github.com/liuzichen221/TrackAnypoint` 未登录访问也是 404（仓库为私有）。GitHub Free 的私有仓库不能开 Pages，所以**线上页面从未真正发布**。见 §11。
- **当前本地预览**：`http://<server>:8900`，由 `python3 -m http.server 8900 --bind 0.0.0.0`（PID 1858274）提供，内容目录 `/mnt/vdc1/zichen_liu/tmp/preview`，但该目录是 **2026-11-24 10:39 的旧构建**，不含 `docs/Tutorial.md` 里未提交的 `bg_image` 文案修改。重建方法见 §4。
- **本机没有 Ruby / Jekyll / bundle**。现有可用方案是用一个 Python 脚本模拟 Jekyll 构建（§4.3），脚本位于仓库外 `/mnt/vdc1/zichen_liu/tmp/shots/build_preview.py`，**随时可能被清理**，完整代码已抄录在本文档 §4.3。
- **唯一未提交改动**：`docs/Tutorial.md` 一行（`blackout_other_ids` 说明改为 `bg_image` 语义）。除此之外 `docs/` 与 HEAD 一致。
- **接手后最常见的三件事**：改首页文案/图表 → 改 `docs/index.html`；改教程 → 改 `docs/Tutorial.md`；改样式 → 改 `docs/_sass/_*.scss`。改完必须本地重建预览并在 8900 上看一眼（§10 有验收清单）。

---

## 1. 定位、受众与边界

| 项 | 说明 |
|---|---|
| 目的 | 项目/论文主页：让访客在一屏内理解方法、看到 demo、读到指标、找到代码与教程 |
| 语言 | 全站英文，`<html lang="en">`，无 i18n。中文只出现在字体 fallback 里 |
| 内容来源 | 手写 HTML/Markdown，无 CMS、无 API、无构建时数据抓取 |
| 运行时依赖 | 只有 `/assets/main.js`，原生 JS，无第三方库 |
| 外部资源 | 仅 GitHub 链接（代码、LICENSE、Issues）与 demo 视频（当前缺失）。**不加载任何 CDN 字体/脚本** |
| 不在范围内 | 不做用户登录、不做评论、不做分析统计、不做搜索 |
| 与仓库其它文档的关系 | `README.md` / `README_EN.md` / `WEB_GUIDE*.md` 是 GitHub 上的说明；`docs/Tutorial.md` 是网站版教程，内容与 GUI 行为重叠，**GUI 改动后需人工同步 Tutorial** |

站点标题与仓库名不一致是历史原因：仓库叫 `TrackAnypoint`，站点品牌叫 **μTracker**（`_config.yml` 的 `title`、导航 brand、页脚、JSON-LD 都写 μTracker）。改品牌时这几个地方要一起改。

---

## 2. 技术栈与部署模型

### 2.1 构建链

```
docs/
├── _config.yml          # Jekyll 站点配置（title/url/baseurl/markdown/sass/permalink/paper…）
├── _layouts/            # default.html → page.html（page 继承 default）
├── _includes/head.html  # 唯一的 include，被 default 引入
├── _sass/               # 分片 SCSS，由 css/style.scss @import
├── css/style.scss       # 带 front matter 的入口，Jekyll 编译为 /css/style.css
├── assets/main.js       # 原样拷贝
├── images/              # 原样拷贝（favicon.svg 等）
├── index.html           # 首页（layout: default）
├── Tutorial.md          # layout: page，permalink /Tutorial/
├── Datasets.md          # layout: page，permalink /Datasets/
├── Method.md            # layout: page，permalink /Method/（空页）
├── 404.html             # layout: default，permalink /404.html
└── Gemfile              # github-pages + webrick（本地 Ruby 预览用）
```

- `markdown: kramdown`、`highlighter: rouge`（当前没有需要高亮的代码块，`rouge` 只是默认配置）。
- `sass: {sass_dir: _sass, style: :compressed}`：线上 CSS 压缩；本地 Python 预览脚本用 `expanded`，仅体积差异。
- `permalink: pretty` 是全局默认，但每个子页都显式写了 `permalink: /Tutorial/` 这类固定路径，实际以 front matter 为准。
- `exclude: ['Gemfile', 'Gemfile.lock', 'README.md', 'vendor']`：这些不会被发布。
- 没有 `_plugins/`、没有 `_data/`、没有 collections、没有分页、没有 `CNAME`、没有 `.nojekyll`。
- **没有 `.github/workflows/`**：发布完全依赖 GitHub Pages 自带构建。

### 2.2 GitHub Pages 发布模型（当前未生效）

预期配置（GitHub 仓库 Settings → Pages）：

- Source: **Deploy from a branch**
- Branch: `main`，Folder: **`/docs`**
- 站点 URL: `https://liuzichen221.github.io/TrackAnypoint/`（`url` + `baseurl` 拼出来的）

阻塞点：仓库私有（未登录访问 404）。GitHub Free 的私有仓库不支持 Pages，因此线上 404。要真正上线，需要三选一：

1. 把仓库改为 public（最直接，与 MIT License 一致）；
2. 升级 GitHub 付费计划，为私有仓库开 Pages；
3. 把 `docs/` 构建产物发布到另一个公开仓库（如 `gh-pages` 分支或独立 repo），并同步修改 `_config.yml` 的 `url`/`baseurl`。

无论哪种，都要检查 Pages 构建日志（Actions → pages build and deployment），并确认 `baseurl` 与最终 URL 路径一致。

### 2.3 `baseurl` 规则（改模板时最容易错的一点）

线上站点挂在子路径 `/TrackAnypoint`，所以**所有站内链接/资源必须写成**：

```liquid
{{ site.baseurl }}/Tutorial/
{{ site.baseurl }}/css/style.css
{{ site.baseurl }}/images/favicon.svg
```

规则：

- 模板（layout/include/首页 HTML）里的站内链接一律带 `{{ site.baseurl }}`；
- Markdown 页面正文里如果写站内绝对路径，也要带 `{{ site.baseurl }}`（Liquid 在 Markdown 之前执行）；
- 只有外链（`https://github.com/...`）和纯锚点（`#citation`）不需要；
- 本地 Python 预览脚本会把 `baseurl` 置空，所以本地看到的是 `/Tutorial/`，这**是故意的**（见 §4.3）。不要在本地预览里检查"链接是否带 `/TrackAnypoint`"，那要在模拟生产路径时检查（§4.4）。

---

## 3. 目录与文件职责（逐个文件）

| 文件 | 规模 | 职责 / 改动时机 |
|---|---|---|
| `_config.yml` | ~30 行 | 站点标题、描述、url/baseurl、markdown/sass、permalink、`repo` 信息、`paper`/`authors`/`affiliation`/`venue`（空占位） |
| `_layouts/default.html` | ~61 行 | 全站骨架：skip link、sticky 顶部导航（Approach/Dataset/Tutorial/Code）、`<main class="container">`、页脚三栏、加载 `main.js` |
| `_layouts/page.html` | ~22 行 | 子页：`article.page` 两栏（正文 + 右侧 sticky TOC）；读 `page.kicker`/`page.subtitle`/`page.toc`；layout 继承 default |
| `_includes/head.html` | ~33 行 | `<head>`：title 规则、meta description（page 优先，否则 site）、canonical、OG/Twitter 卡片、favicon、CSS、静态 JSON-LD（SoftwareSourceCode） |
| `css/style.scss` | 8 行 | 仅 front matter + 6 个 `@import`；**构建后才有 `/css/style.css`，不要手工维护它** |
| `_sass/_variables.scss` | ~28 行 | 设计 token（字体、颜色、容器宽度、导航高度） |
| `_sass/_base.scss` | ~331 行 | reset、排版、链接、`container`/`measure`、code/pre、表格、`.fig`、`.callout`、页脚、`.tag`、打印与 reduced-motion |
| `_sass/_nav.scss` | ~145 行 | 顶部导航、品牌、下划线 hover、移动端汉堡菜单（checkbox hack） |
| `_sass/_landing.scss` | ~227 行 | 首页专用：hero、按钮、stats、section、steps、features、notes |
| `_sass/_page.scss` | ~112 行 | 子页：两栏网格、页头、右侧 TOC、`.refs`、`.bibtex` |
| `_sass/_extras.scss` | ~248 行 | 首页 section 导航、lightbox、copy 按钮、credits、claims、demo 槽位、chart 槽位 |
| `assets/main.js` | ~114 行 | scrollspy、图片 lightbox、复制按钮、demo 视频按需替换 |
| `index.html` | ~301 行 | 首页全部内容（见 §6） |
| `Tutorial.md` | ~331 行 | 教程 9 节（front matter 自带 TOC 数组） |
| `Datasets.md` | ~98 行 | 下载表、输入文件格式、legacy 转换命令、数据集表、评测协议、监督基线 |
| `Method.md` | 5 行 | 只有 front matter，正文为空 → 页面只有标题「Approach」 |
| `404.html` | 11 行 | 居中 404 文案 + 回首页链接 |
| `images/favicon.svg` | — | 唯一被引用的图片 |
| `images/method.svg`、`pipeline.svg`、`results-hota.svg`、`results-hota-warm.svg` | — | **当前未被任何页面引用**（早期版本遗留），可删可复用 |
| `Gemfile` | 7 行 | `github-pages` gem + `webrick`；`Gemfile.lock` 未提交 |

`Gemfile.lock` 缺失意味着 `bundle install` 每次可能解析到不同版本；如果恢复 Ruby 预览，建议把 lock 提交进仓库。

---

## 4. 构建与预览（三种方式）

### 4.1 方式 A：线上 GitHub Pages（最终形态，目前 404）

见 §2.2。推送到 `main` 后由 Pages 自动构建 `docs/`，产物在 `https://liuzichen221.github.io/TrackAnypoint/`。没有本地步骤，反馈只有 Pages 构建日志。

### 4.2 方式 B：Ruby / Jekyll 本地预览（本机未安装）

需要 Ruby（建议 2.7 或 3.0，`github-pages` gem 对新版 Ruby 兼容性差）+ bundler：

```bash
cd /mnt/vdc1/zichen_liu/trackanypoint/docs
bundle install                     # 首次，需要网络
bundle exec jekyll serve --baseurl "" --port 4000
# 或者只构建：
bundle exec jekyll build --baseurl ""
```

说明：

- `--baseurl ""` 让本地 `http://127.0.0.1:4000/` 直接可用；不置空则要访问 `http://127.0.0.1:4000/TrackAnypoint/`，且很多资源会 404。
- 构建产物在 `docs/_site/`。**`_site/`、`.jekyll-cache/`、`.sass-cache/` 都没有写进 `.gitignore`**，构建后务必删除或补 ignore，避免误提交。
- 本机当前 `ruby`/`jekyll`/`bundle` 均不存在，系统 Python 也没有 `venv`（`ensurepip` 缺失），所以这条路目前只能在别的机器上走。

### 4.3 方式 C：无 Ruby 的 Python 预览构建器（当前实际使用）

原理：PyYAML 解析 front matter + python-liquid 渲染 Liquid + Python-Markdown 渲染 Markdown + libsass 编译 SCSS，手工套用 layout/include，复刻 Jekyll 输出结构。**只用于本地看效果，不是发布链的一部分。**

依赖安装（本机已验证可行；`eloftr_web` 环境是 Python 3.12，装有 pip）：

```bash
/mnt/vdc1/zichen_liu/miniconda3/envs/eloftr_web/bin/python -m pip install \
  --target /mnt/vdc1/zichen_liu/tmp/pylibs \
  pyyaml markdown python-liquid libsass
```

运行（脚本在仓库外，建议先复制一份到 `devdocs/tools/build_preview.py` 长期保存）：

```bash
cd /mnt/vdc1/zichen_liu/tmp
PYTHONPATH=/mnt/vdc1/zichen_liu/tmp/pylibs \
  /mnt/vdc1/zichen_liu/miniconda3/envs/eloftr_web/bin/python \
  /mnt/vdc1/zichen_liu/tmp/shots/build_preview.py
```

输出到 `/mnt/vdc1/zichen_liu/tmp/preview`（脚本会先整目录删除再重建），并打印每个页面的字节数；若有未解析的 Liquid，会打印 `UNRESOLVED: [...]`。

**完整脚本（2026-11-30 版本，逐字抄录）**：

```python
"""Minimal Jekyll-compatible preview builder (verification only, not shipped)."""
import os
import re
import sys
import shutil
import yaml
import markdown
import sass
from liquid import Environment, FileSystemLoader

SRC = "/mnt/vdc1/zichen_liu/trackanypoint/docs"
OUT = "/mnt/vdc1/zichen_liu/tmp/preview"

cfg = yaml.safe_load(open(f"{SRC}/_config.yml"))
site = dict(cfg)
# Local preview is served at the server root, so GitHub Pages' project baseurl
# would make every asset/link 404 (page renders as unstyled text).
site["baseurl"] = ""
site["url"] = ""
site["repo"] = cfg["repo"]

env = Environment(loader=FileSystemLoader([f"{SRC}/_includes", f"{SRC}/_layouts"]))


def split_front_matter(text):
    m = re.match(r"^---[ \t]*\n(.*?)---[ \t]*\n", text, re.S)
    if not m:
        return {}, text
    return (yaml.safe_load(m.group(1)) or {}), text[m.end():]


def render(text, ctx):
    # Jekyll allows unquoted include names; python-liquid needs quotes.
    text = re.sub(r"{%\s*include\s+([\w./-]+)\s*%}", r'{% include "\1" %}', text)
    return env.parse(text).render(dict(ctx))


def apply_layout(meta, body, page_url):
    layout = meta.get("layout")
    while layout:
        lpath = f"{SRC}/_layouts/{layout}.html"
        lmeta, lbody = split_front_matter(open(lpath).read())
        ctx = {
            "site": site,
            "page": dict(meta, url=page_url),
            "content": body,
        }
        body = render(lbody, ctx)
        layout = lmeta.get("layout")
    return body


def build():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    shutil.copytree(f"{SRC}/images", f"{OUT}/images")
    shutil.copytree(f"{SRC}/assets", f"{OUT}/assets")
    os.makedirs(f"{OUT}/css")

    _, scss = split_front_matter(open(f"{SRC}/css/style.scss").read())
    css = sass.compile(
        string=scss,
        include_paths=[f"{SRC}/_sass"],
        output_style="expanded",
    )
    open(f"{OUT}/css/style.css", "w").write(css)

    pages = {
        "index.html": ("index.html", "/"),
        "Tutorial.md": ("Tutorial/index.html", "/Tutorial/"),
        "Datasets.md": ("Datasets/index.html", "/Datasets/"),
        "Method.md": ("Method/index.html", "/Method/"),
        "404.html": ("404.html", "/404.html"),
    }
    for src, (dst, url) in pages.items():
        meta, body = split_front_matter(open(f"{SRC}/{src}").read())
        body = render(body, {"site": site, "page": dict(meta, url=url)})
        if src.endswith(".md"):
            body = markdown.markdown(
                body, extensions=["tables", "fenced_code", "attr_list", "md_in_html"]
            )
        html = apply_layout(meta, body, url)
        out_path = os.path.join(OUT, dst)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        open(out_path, "w").write(html)
        title = meta.get("title", src)
        leftovers = re.findall(r"{[{%][^}]*[}%]}", html)
        print(f"{src:14s} -> {dst:22s} {len(html):6d} bytes  title={title}")
        if leftovers:
            print("   UNRESOLVED:", leftovers[:5])


if __name__ == "__main__":
    build()
    print("preview at", OUT)
```

已知行为/坑：

- **`UNRESOLVED: ['{{μTracker contributors}}']` 是误报**：它来自首页 citation 代码块里的 `{% raw %}...{% endraw %}`（BibTeX 中 `author = {{μTracker contributors}}`）。`{% raw %}` 已正确保留原文，不用处理。
- 脚本硬编码了 5 个页面映射；**新增页面必须同时改脚本的 `pages` 字典**，否则本地预览看不到。
- 只复制 `images/` 和 `assets/`；若以后新增顶层静态目录（如 `demos/`、`fonts/`），要补 `copytree`。
- 脚本把 `site.url`、`site.baseurl` 都清空，所以 canonical/OG 里是 `/Tutorial/` 这种相对值，仅本地可忽略。
- python-liquid 对 include 语法更严格，脚本用正则给无引号 include 名补引号；新模板请统一写 `{% include "head.html" %}` 更稳。
- Python-Markdown 与 kramdown 存在差异：kramdown 的 IAL（`{: .class}`）、脚注、智能引号等行为不同。当前内容只用了表格、fenced code、`attr_list`、`md_in_html`，够用；若引入 kramdown 专有语法，可能出现"本地正常、线上异常"，以线上为准。
- `yaml.safe_load` 能把 `title:               μTracker` 正常解析；但 Jekyll 允许的一些 YAML 特性（自定义标签等）不支持。
- libsass 0.23 对新版 SCSS 特性支持有限（当前代码没问题）；`@import` 会被展开，无 source map。

### 4.4 本地服务与"模拟生产 baseurl"

当前服务（旧构建）：

```bash
# 已存在：PID 1858274，0.0.0.0:8900，目录 /mnt/vdc1/zichen_liu/tmp/preview
python3 -m http.server 8900 --bind 0.0.0.0
```

刷新预览的顺序（构建脚本会 `rmtree` 输出目录，先把服务停掉更稳）：

```bash
kill 1858274                     # 停旧服务（先 ss -lntp | grep 8900 确认 PID）
# 运行 §4.3 的构建命令
cd /mnt/vdc1/zichen_liu/tmp/preview
nohup python3 -m http.server 8900 --bind 0.0.0.0 >/tmp/preview_server.log 2>&1 &
```

验证：

```bash
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8900/
curl -s http://127.0.0.1:8900/Tutorial/ | grep -c 'bg_image'   # 应 ≥1
```

模拟线上子路径（检查 `{{ site.baseurl }}` 是否漏写）：构建时临时把 `site["baseurl"]` 设为 `"/TrackAnypoint"`、输出到 `.../prodlike/TrackAnypoint`，再 serve `.../prodlike`，访问 `http://127.0.0.1:8901/TrackAnypoint/`。或者直接 grep 产物里的站内链接：

```bash
grep -o 'href="/[^"]*"' /mnt/vdc1_zichen_liu/tmp/preview/index.html | sort -u
```

---

## 5. 页面与内容模型

### 5.1 front matter 字段

| 字段 | 作用 |
|---|---|
| `layout` | `default` 或 `page` |
| `title` | `<title>` 与页头 `<h1>`；值为 `Home` 时不会拼进 `<title>` |
| `description` | 覆盖 `site.description`，用于 meta/OG |
| `permalink` | 输出路径（子页必须显式写） |
| `kicker` | 子页页头小标签（`page.html` 支持，当前无人使用） |
| `subtitle` | 子页页头副标题（当前无人使用） |
| `toc` | 右侧目录数组，元素形如 `{label: "Requirements", id: requirements}` |

`_config.yml` 里的全局占位：`paper.url`、`authors`、`affiliation`、`venue` 全为空。首页 hero 的 meta 区块只在作者/机构/venue 任一非空时渲染；`Paper` 按钮在 `paper.url` 为空时 href 退化为 `#citation` 并去掉 primary 样式。

### 5.2 layout 链与 include

```
page.html (front matter: layout: default)
  └─ default.html
       ├─ {% include head.html %}
       ├─ nav + <main>{{ content }}</main> + footer
       └─ <script src="{{ site.baseurl }}/assets/main.js" defer>
```

- `page.html` 输出：`<article class="page">` → `.page-body`（页头 + `{{ content }}`）+ 可选 `<aside class="page-toc">`。
- `index.html` 直接用 `default`，没有右侧 TOC。
- `404.html` 用 `default`，内联 `style="padding:5rem 0"`。
- `head.html` 是唯一 include；新增 include 要确认 python-liquid 预览也能找到（loader 已包含 `_includes`）。
- 导航 active 判断直接用字符串比较 `page.url == "/Tutorial/"`，所以 permalink 必须带首尾斜杠。

### 5.3 Markdown / kramdown 约定

- `Tutorial.md` 的章节标题故意写成 **HTML** `<h2 id="...">`，目的是让 id 与 front matter 的 `toc` 完全一致（kramdown 自动 id 规则不同，容易对不上）。新增章节时：写 `<h2 id="xxx">`，并在 `toc` 数组里加 `{label: "...", id: xxx}`。
- 标题与表格、代码块之间要留空行，kramdown 才会按块解析。
- front matter 结束的 `---` 后面必须跟空行（`split_front_matter` 与 kramdown 都依赖这个换行）。
- 首页 citation 的 BibTeX 用 `{% raw %}...{% endraw %}` 包住，防止 Liquid 把 `{{μTracker contributors}}` 当变量。
- 站内链接写法见 §2.3；纯锚点（`#abstract`）不要加 baseurl。

### 5.4 各页内容概要

**首页 `index.html`（layout: default）**

| 顺序 | 区块 | id / 类 | 内容 |
|---|---|---|---|
| 1 | Hero | `.hero` | 标签「Open source · MIT」、H1、可选作者/机构/venue、4 个按钮（Paper/Code/Tutorial/Dataset） |
| 2 | 页内导航 | `.section-nav` | 6 个锚点：abstract / demos / usage / method / results / citation |
| 3 | Abstract | `#abstract` | 一段约 200 词的摘要，含 0.890 HOTA / 9.50 px 等数字 |
| 4 | Demos | `#demos` | 2×2 `.demo-slot`（mouse/fish/worm/fly），`data-video` 指向 `/demos/*.mp4`，`data-poster` 指向 `/demos/*.jpg` |
| 5 | Usage | `#usage` | 4 步有序列表 + 终端代码块（`#quickstart` + Copy 按钮） |
| 6 | Method | `#method` | 一段说明 + 3 个 `.step`（01 Segment / 02 Self-supervised training / 03 Inference）+「Approach →」链接 |
| 7 | Results | `#results` | 内联 SVG 横向条形图（viewBox 900×340，基线 x=250）+ HOTA/RMSE 表格（`tr.is-ours` 高亮本方法） |
| 8 | Citation | `#citation` | 说明文字 + BibTeX 代码块（`#bibtex` + Copy）+ 致谢小字 |

图表数值必须与摘要/表格一致：HOTA 0.890（HRNet）/0.885（RepVGG）/0.840（DLC-SA N70）/0.831（DLC N90）/0.609（SLEAP N100）；RMSE 9.50 / 9.67 / 21.75 / 19.77 / 38.01。改动数据时同时改：摘要句子、SVG 的 `<rect width>` 与数值 `<text>`、表格、figcaption。

SVG 条形图坐标换算：`width = value * 600`（基线 x=250，1.0 处 x=850）。当前值对应 534 / 530.9 / 504.1 / 498.4 / 365.2；条形 `y` 依次 40/85/130/175/220；标签 `y` = 条形中心 + 4（56/101/…）；数值 `<text>` 的 `x` ≈ 条形右端 + 4。

**Tutorial（9 节，右侧 TOC）**：Requirements、Install、Launch、GUI walkthrough、Project YAML、Command line、Outputs、Troubleshooting、Pipeline internals。内容与 GUI 实现强耦合（模式名、阶段名、产物路径、配置键），GUI 改动后需同步；当前未提交的改动就在 YAML 章节的 `blackout_other_ids` 行。

**Datasets**：下载表（4 个 recording，状态 On request）、三种输入文件 JSON/CSV 示例、`scripts/convert_inputs.py` 转换命令、数据集表、评测协议（不插值、计 FP、按视频分段再合并）、监督基线（`bench/`）。

**Method**：只有 front matter，页面渲染为「Approach」标题 + 空正文。首页和导航都链接到它，属于已知缺口（§11）。

**404**：`permalink: /404.html`，GitHub Pages 会自动使用。

---

## 6. 首页结构细节（改首页必读）

- 所有 section 用 `<section class="section" id="...">`；`_landing.scss` 给 `section + section` 加细分隔线，给 `> h2::before` 加一条 28×2 的 accent 短线。**不要给 `<h2>` 手动加装饰**。
- `.section-nav` 是 sticky（`top: $nav-h`），移动端 `top: 56px`；active 状态由 `main.js` 的 IntersectionObserver 维护，依赖 `a[href^='#']` 与目标 `id` 完全对应。改 id 必须同步导航。
- 首页锚点滚动位置由 `.section { scroll-margin-top: calc(64px + 16px) }` 保证不被导航遮住。
- 首页 section 的 `h2` 不要加 id（id 在 section 上）；Tutorial 那套 `<h2 id>` 只适用于子页。
- `.fig` 自动编号（`body { counter-reset: fig }` + `.fig { counter-increment: fig }` + `figcaption::before`），新增图不用手写「Figure N」。`.chart-slot` 也参与同一计数器。
- 图表如果是 `<img>` 会被 lightbox 接管（`.fig img`）；当前是内联 `<svg>`，**不会被 lightbox 放大**。想让图表可放大，改成 `.fig img` 指向 SVG/PNG 文件。
- 表格统一包 `.table-wrap`（移动端横向滚动、圆角边框）；数字列加 `class="num"` 右对齐；本方法行加 `class="is-ours"` 高亮。
- 代码块结构：`.code-block > .code-head（label + button.code-copy[data-copy="#id"]）+ pre > code#id`。`data-copy` 的值必须是 CSS 选择器，且目标存在。
- 首页数字与 `README`/论文若不一致，以论文表格为准，并同步本页三处。

---

## 7. 设计系统（tokens 与组件清单）

### 7.1 tokens（`_sass/_variables.scss`）

| Token | 值 | 用途 |
|---|---|---|
| `$serif` | Source Serif 4 → Iowan Old Style → Palatino → Georgia → Songti SC | 标题、品牌、大数字 |
| `$font` | Inter → system-ui/Segoe/PingFang/Microsoft YaHei | 正文 |
| `$mono` | SFMono-Regular → Menlo → Consolas | 代码、step 编号 |
| `$ink` / `$ink-soft` | `#3a3a39` / `#52504b` | 主文字 / 次级文字 |
| `$muted` | `#75726b` | 弱化文字/标签 |
| `$line` / `$line-soft` | `#e3e0d8` / `#efece6` | 边框 / 分隔 |
| `$bg` / `$bg-soft` | `#f5f4f0` / `#eeece6` | 底色块 |
| `$page` | `#ffffff` | 页面底色、导航底 |
| `$accent` / `$accent-ink` / `$accent-bg` | `#0b6b5f` / `#08544b` / `#eef4f0` | 链接与强调 / hover / 浅底 |
| `$container` / `$measure` | 1120px / 740px | 主容器 / 阅读宽度（`.measure`） |
| `$nav-h` | 64px | sticky 导航高度，多处 `calc()` 依赖 |

注意：**字体没有网络加载**，完全依赖访客系统字体。想统一观感需要自己托管 woff2 并加 `@font-face`（当前未做）。

### 7.2 组件类清单（可直接复用）

| 类 | 定义位置 | 用途 |
|---|---|---|
| `.container` / `.measure` / `.center` / `.muted` / `.small` | `_base` | 布局与文字工具类 |
| `.skip` | `_base` | 键盘跳转链接 |
| `.code-block` / `.code-head` / `.code-copy` | `_base` + `_extras` | 带标题栏和复制按钮的代码块 |
| `.table-wrap` / `td.num` / `tr.is-ours` / `caption` | `_base` | 表格 |
| `.fig` / `.fig-frame` / `.figure-group` | `_base` | 自动编号的图 |
| `.callout` / `.callout-title` | `_base` | 提示框（未使用） |
| `.tag` | `_base` | 胶囊标签（hero 用了） |
| `.footer*` / `.ftr-*` | `_base` + `default.html` | 页脚 |
| `.hero` / `.hero-tag` / `.hero-meta` / `.hero-authors` / `.hero-affil` / `.hero-venue` / `.btn-row` / `.btn(.primary)` / `.arrow` | `_landing` | 首页头部 |
| `.stats` / `.stat` / `.stat-num` / `.stat-lbl` | `_landing` | 四宫格数据条（未使用） |
| `.section` / `.section-kicker` / `.lede` / `.section-abstract` | `_landing` | 首页区块节奏 |
| `.steps` / `.step` / `.step-no` | `_landing` | 三步方法卡 |
| `.features` / `.feature` | `_landing` | 三列特性（未使用） |
| `.notes` | `_landing` | 双栏说明（未使用） |
| `.page` / `.page-body` / `.page-header` / `.page-subtitle` / `.page-toc` / `.toc-head` | `_page` | 子页两栏 |
| `.refs` / `.bibtex` / `.copy-btn` | `_page` | 参考文献、旧版 bibtex 样式（未使用；现用 `.code-block`） |
| `.section-nav` / `.lightbox` | `_extras` | 首页页内导航 / 图片放大层 |
| `.credits` / `.claims` / `.claim` / `.claim-link` | `_extras` | 首页补充模块（未使用） |
| `.demo-grid` / `.demo-slot` / `.demo-frame(.has-video)` / `.demo-badge` / `.demo-title` / `.demo-note` | `_extras` | demo 槽位 |
| `.chart-slot` / `.chart-frame` | `_extras` | 图表占位（未使用） |

未使用的组件是可选素材，不算 bug；删除前先 grep 确认（如 `grep -rn 'class="claims"' docs/`）。

### 7.3 响应式断点

| 断点 | 变化 |
|---|---|
| 900px | `.page` 单列、`.page-toc` 隐藏；`.steps` 单列 |
| 860px | 导航变汉堡（checkbox hack）、品牌名隐藏；`.features` 单列 |
| 820px | `.claims` 单列 |
| 760px | 正文字号 16px、h1/h2 缩小、container 内边距 18px、页脚单列、`.demo-grid` 单列、`.stats` 两列、`.notes` 单列 |
| 640px | `.section-nav` 上移到 56px、间距缩小 |

另有 `prefers-reduced-motion`（关闭动画/平滑滚动）与打印样式（隐藏导航/页脚/目录/按钮，图与表避免断页）。

---

## 8. `assets/main.js` 交互契约

全部逻辑在 IIFE 内，`"use strict"`，无依赖，`defer` 加载。四个功能：

1. **Scrollspy**：选择 `.section-nav a[href^='#']`，按 `href` 的 `#id` 分组；`IntersectionObserver` 的 `rootMargin` 为 `-15% 0px -70% 0px`；进入视口时清空所有 `is-active` 再给对应链接加上。不支持 IntersectionObserver 时静默降级。
2. **Lightbox**：选择 `.fig img`，动态创建 `div.lightbox` + `<img>` 追加到 body；点击图片用 `currentSrc || src` 显示大图，点击遮罩或按 Escape 关闭，打开时锁 `body.overflow`。**只对 `<img>` 生效，内联 `<svg>` 不生效。**
3. **Copy 按钮**：选择 `[data-copy]`，用 `document.querySelector(btn.dataset.copy)` 找目标，`navigator.clipboard.writeText(textContent.trim())`；成功后按钮文字变 "Copied"，1.4s 恢复。需要安全上下文（https 或 localhost）；用 `http://<server-ip>:8900` 打开时复制会静默失败。
4. **Demo 槽位**：选择 `.demo-slot[data-video]`，对 `data-video` 发 `HEAD`；200 时清空 `.demo-frame`、加 `has-video`，插入 `<video controls muted loop playsinline preload="metadata">` + `<source type="video/mp4">`，`poster` 取 `data-poster`；非 200 / 网络错误保持占位。因为用 `HEAD`，本地必须是 HTTP 服务（`file://` 下 fetch 失败 → 永远占位）。

新增交互时沿用这个结构（查询 DOM → 绑定 → 无结果直接 return），不要引入库。

---

## 9. 常见编辑 SOP

### 9.1 改首页文案/数字

1. 改 `docs/index.html` 对应 section（摘要、steps、table、SVG）；
2. 数字四处同步：摘要正文、SVG `<rect width>` 与 `<text>`、表格、figcaption；
3. 本地重建预览（§4.3）→ 打开 `#results` 核对条形长度与标签不重叠；
4. 移动端（<760px）看表格横向滚动是否正常。

### 9.2 新增一个子页

1. 在 `docs/` 下建 `NewPage.md`：

```markdown
---
layout: page
title: New page
permalink: /NewPage/
toc:
  - {label: "First", id: first}
---

## First

正文……
```

2. 页内标题用 `<h2 id="first">`（与 toc 对齐）或 `## First`（无 TOC 时）；
3. 在 `_layouts/default.html` 的 `.nav-links` 加链接（带 `{{ site.baseurl }}` 和 `is-active` 判断）；
4. 可选：首页/页脚加入口；
5. **把新页面加进 Python 预览脚本的 `pages` 字典**（§4.3），否则本地看不到；
6. 重建并检查：`/NewPage/` 可访问、导航高亮、TOC 可点、`<title>` 正确。

### 9.3 新增/替换 demo 视频

1. 建 `docs/demos/`，放 `mouse.mp4` + `mouse.jpg`（海报），命名与 `index.html` 的 `data-video`/`data-poster` 对应；
2. **`.gitignore` 有 `*.mp4` 和 `*.avi`**，直接 `git add` 会被忽略。要么 `git add -f docs/demos/mouse.mp4`，要么在 `.gitignore` 末尾加：

```gitignore
!docs/demos/*.mp4
```

3. 视频建议 H.264 + yuv420p、宽度 ≤1280、几秒循环、体积几 MB；
4. 本地验证：DevTools Network 里 HEAD 返回 200，占位被替换成播放器；若 200 但仍占位，检查 `.demo-frame` 是否存在、`data-poster` 是否拼错；
5. 预览构建脚本只复制 `images/`、`assets/`，**新增 `demos/` 后要在脚本里补 `copytree`**，否则本地 404（线上 Jekyll 会自动复制）。

### 9.4 新增图片

1. 放 `docs/images/`，用 `<img src="{{ site.baseurl }}/images/xxx.png" alt="...">`；
2. 想要自动编号 + 圆角边框 + lightbox：包进 `<figure class="fig">` + `<figcaption>`；
3. 想避免 lightbox：不要放在 `.fig` 内，或不用 `<img>`；
4. 手机端 `max-width:100%` 已全局生效。

### 9.5 改配色/字体/宽度

只改 `_sass/_variables.scss`，然后重建。**不要在页面里内联颜色**（首页 SVG 里硬编码了 `#0b6b5f`、`#52504b`、`#cbc4b6` 等，改 accent 时需手动同步 SVG 内的 `<style>` 与 `fill`）。改 `$nav-h` 后检查 `.section`、`.page h2`、`.page-toc` 的 `scroll-margin-top`/`top` 计算是否仍合适。

### 9.6 填论文信息

`_config.yml` 里取消空值：

```yaml
paper:
  url: https://arxiv.org/abs/xxxx
authors: A. Author, B. Author
affiliation: Some University
venue: NeurIPS 2026
```

首页 hero 会自动出现作者块，Paper 按钮自动变成 primary 外链；无需改模板。

### 9.7 写 Method 页

`docs/Method.md` 目前只有 front matter。补正文时可直接用 `.steps`、`.fig`、`.table-wrap`、`.callout` 等现成类；要右侧 TOC 就在 front matter 加 `toc` 并把章节写成 `<h2 id="...">`。`images/method.svg`、`pipeline.svg` 是现成素材，可 `<img>` 引入。

### 9.8 404

`404.html` 是 GitHub Pages 的默认 404，permalink 固定 `/404.html`。不要改成 `404.md`；要自定义样式就沿用 `layout: default`。

### 9.9 改教程（Tutorial）

- 章节顺序/标题改动：同步 front matter `toc` 与 `<h2 id>`；
- 命令/产物路径改动：与仓库实际行为核对（GUI 文档 `devdocs/gui-web.md` 有完整 API/产物说明）；
- 改完本地重建，并检查长表格在 760px 下的横向滚动；
- 提交前确认 `<h2>` 与 `toc` id 一一对应。

### 9.10 新增长页/文档

若内容很长，优先新建 `layout: page` 的 Markdown 页而不是堆进首页；首页只保留摘要级内容，细节链接到子页，避免破坏单屏叙事。

---

## 10. 发布与验收清单

### 10.1 每次改动后的最小验收

```bash
# 1) 构建（§4.3），确认没有真正的 UNRESOLVED（bibtex 那条是误报）
# 2) 产物与源码对齐
grep -c 'bg_image' /mnt/vdc1/zichen_liu/tmp/preview/Tutorial/index.html   # 抽查刚改的内容
# 3) 关键页面可访问
for p in / /Tutorial/ /Datasets/ /Method/ /404.html /css/style.css /assets/main.js /images/favicon.svg; do
  printf '%-20s %s\n' "$p" "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8900$p)"
done
# 4) 未解析 Liquid（排除 raw bibtex）
grep -rn '{%\|{{' /mnt/vdc1_zichen_liu/tmp/preview --include='*.html' | grep -v 'μTracker contributors' | head
```

### 10.2 人工检查项

- [ ] 顶部导航四个链接可用，当前页 `is-active` 下划线正确；
- [ ] 首页 `.section-nav` 滚动高亮随区块变化；点击锚点不被导航遮挡；
- [ ] 所有内部链接路径正确（线上应为 `/TrackAnypoint/...`）；
- [ ] demo 槽位：有视频则出现播放器，无视频则占位且无 JS 报错；
- [ ] 所有 `.fig img` 可点开 lightbox，Esc 可关；
- [ ] Copy 按钮在 https/localhost 下可用；
- [ ] 760 / 860 / 900px 三个宽度无横向溢出（表格在 `.table-wrap` 内滚动属正常）；
- [ ] 404 页面正常、返回首页链接正确；
- [ ] `<title>`、meta description、canonical 指向正确页面；
- [ ] 打印预览（Ctrl+P）隐藏导航与页脚；
- [ ] 若新增页面：导航、页脚、首页入口、预览脚本 `pages` 四处都加了。

### 10.3 上线前（Pages 可用后）

- [ ] 仓库可见性/Pages 设置正确（§2.2）；
- [ ] `_config.yml` 的 `url`/`baseurl` 与实际地址一致；
- [ ] 构建产物中所有站内链接都以 `/TrackAnypoint` 开头；
- [ ] Pages 构建日志无 Liquid/Sass 报错；
- [ ] 线上抽查首页、Tutorial、Datasets、404、demo HEAD；
- [ ] 提交 `Gemfile.lock`（若恢复 Ruby 构建）；
- [ ] 把 `_site/`、`.jekyll-cache/`、`.sass-cache/` 加入 `.gitignore`（如果本地跑过 Jekyll）。

---

## 11. 已知缺口 / 待办（按优先级）

1. **站点未发布**：GitHub Pages 404（仓库私有）。需要产品决策：公开仓库 / 付费 Pages / 换托管。
2. **`docs/demos/` 不存在**：首页 4 个 demo 全是占位。素材到位后按 §9.3 接入，注意 `.gitignore` 的 `*.mp4`。
3. **`Method.md` 空页**：导航「Approach」和首页「Approach →」都指向它，点进去只有标题。要么补内容（§9.7），要么暂时从导航移除。
4. **论文元信息为空**：`paper.url`、`authors`、`affiliation`、`venue`。
5. **Tutorial 有未提交改动**（`blackout_other_ids` 一行），且 8900 预览是 11/24 旧构建，未包含该改动。
6. **预览构建器在仓库外**（`/mnt/vdc1/zichen_liu/tmp/shots/build_preview.py`），且有硬编码绝对路径与页面列表；建议复制到 `devdocs/tools/` 并参数化 `SRC`/`OUT`。
7. **无 Ruby 工具链**：本机无法跑真正的 Jekyll，Python 预览与 kramdown 存在差异，发布前最终验证只能依赖 Pages。
8. **`images/method.svg`、`pipeline.svg`、`results-hota*.svg` 未被引用**；首页图表是内联 SVG，两套数据需手工保持一致。
9. **无 OG image / Twitter 大图**，社交分享只有文字卡片。
10. **字体依赖系统**，不同平台观感不同；若追求一致需自托管字体。
11. **无 CI**：没有 HTML 链接检查、没有构建预览、没有部署告警（Pages 内置构建除外）。
12. **内容重复**：`README*.md`、`WEB_GUIDE*.md`、`docs/Tutorial.md` 都在讲用法，GUI 变更时三处需人工同步。
13. **首页 demo 图注与论文表述**：若论文改了口径，摘要、图表、Dataset 页三处要一起改。

---

## 12. 交接注意事项

- **只改 `docs/` 和必要的 `.gitignore`**；不要动 `tap_web/`、`outputs/`、`workspace/`。
- 不要 `git commit` / `git push`，除非明确要求；当前 `docs/Tutorial.md` 有一行未提交改动，保留它。
- 预览构建会重建 `/mnt/vdc1/zichen_liu/tmp/preview`，属正常；不要删除该目录之外的东西。
- 本地预览服务 8900 是用户手动起的进程，重启前先 `ss -lntp | grep 8900` 确认，停掉旧 PID 再起新的，避免端口占用。
- 改完任何模板/Liquid 后，务必用 Python 构建器跑一遍并看 `UNRESOLVED` 输出；改 SCSS 后确认 `css/style.css` 生成且非空。
- 若引入新语法（kramdown IAL、脚注、`{% link %}`、collections），先确认线上 Jekyll 支持且本地预览脚本能处理，否则会出现"本地正常、线上异常"。
- 品牌名是 **μTracker**，仓库名是 **TrackAnypoint**；新增文案时站内统一用 μTracker。
- 站点相关事实以本文件为准；GUI 相关事实见 [gui-web.md](gui-web.md)。
