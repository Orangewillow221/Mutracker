#!/usr/bin/env python3
"""一键在本地预览 μTracker 介绍网站。

用法：
    python devdocs/preview.py                 # 构建并启动，默认 http://127.0.0.1:8900/
    python devdocs/preview.py --port 9000     # 指定端口（被占用会自动顺延）
    python devdocs/preview.py --no-open       # 只启动服务，不自动打开浏览器
    python devdocs/preview.py --build-only    # 只构建，不启动服务

依赖（一次性安装，用运行本脚本的 python）：
    python -m pip install libsass python-liquid markdown pyyaml

说明：本机没有 Ruby/Jekyll，这里用 Python 复刻 GitHub Pages 的渲染流程
（Liquid + kramdown 子集 + SCSS），把 docs/ 构建到临时目录后起一个静态服务器。
仅用于本地预览，不修改 docs/ 下的任何文件，产物也不会进仓库。
"""
import argparse
import functools
import os
import re
import shutil
import socket
import sys
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "docs"
DEFAULT_OUT = Path(os.environ.get("MUTRACKER_PREVIEW_DIR", Path.home() / ".cache" / "mutracker-preview"))

# 构建产物目录（不放进仓库），页面清单与 GitHub Pages 的路径保持一致
PAGES = {
    "index.html": ("index.html", "/"),
    "Tutorial.md": ("Tutorial/index.html", "/Tutorial/"),
    "Datasets.md": ("Datasets/index.html", "/Datasets/"),
    "Method.md": ("Method/index.html", "/Method/"),
    "Gallery.md": ("Gallery/index.html", "/Gallery/"),
    "404.html": ("404.html", "/404.html"),
}


def require_deps():
    missing = []
    for mod, pkg in [("yaml", "pyyaml"), ("markdown", "markdown"),
                     ("sass", "libsass"), ("liquid", "python-liquid")]:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        sys.exit(
            "缺少依赖：%s\n请先安装：\n  %s -m pip install %s"
            % (", ".join(missing), sys.executable, " ".join(missing))
        )


def split_front_matter(text):
    m = re.match(r"^---[ \t]*\n(.*?)---[ \t]*\n", text, re.S)
    if not m:
        return {}, text
    import yaml
    return (yaml.safe_load(m.group(1)) or {}), text[m.end():]


def build(out_dir):
    require_deps()
    import markdown
    import sass
    import yaml
    from liquid import Environment, FileSystemLoader

    cfg = yaml.safe_load(open(SRC / "_config.yml"))
    site = dict(cfg)
    # 本地预览挂在服务器根路径，清掉 GitHub Pages 的 /TrackAnypoint 前缀
    site["baseurl"] = ""
    site["url"] = ""

    env = Environment(loader=FileSystemLoader([str(SRC / "_includes"), str(SRC / "_layouts")]))

    def render(text, ctx):
        # Jekyll 允许 include 名不加引号，python-liquid 需要引号
        text = re.sub(r"{%\s*include\s+([\w./-]+)\s*%}", r'{% include "\1" %}', text)
        return env.parse(text).render(dict(ctx))

    def apply_layout(meta, body, page_url):
        layout = meta.get("layout")
        while layout:
            lmeta, lbody = split_front_matter((SRC / "_layouts" / f"{layout}.html").read_text())
            body = render(lbody, {"site": site, "page": dict(meta, url=page_url), "content": body})
            layout = lmeta.get("layout")
        return body

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    for name in ("images", "assets", "demos", "videos"):
        d = SRC / name
        if d.is_dir():
            shutil.copytree(d, out_dir / name)
    (out_dir / "css").mkdir()

    _, scss = split_front_matter((SRC / "css" / "style.scss").read_text())
    css = sass.compile(string=scss, include_paths=[str(SRC / "_sass")], output_style="expanded")
    (out_dir / "css" / "style.css").write_text(css)

    for src_name, (dst, url) in PAGES.items():
        meta, body = split_front_matter((SRC / src_name).read_text())
        body = render(body, {"site": site, "page": dict(meta, url=url)})
        if src_name.endswith(".md"):
            body = markdown.markdown(
                body, extensions=["tables", "fenced_code", "attr_list", "md_in_html"]
            )
        html = apply_layout(meta, body, url)
        target = out_dir / dst
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(html)
        leftovers = re.findall(r"{[{%][^}]*[}%]}", html)
        print(f"  {src_name:14s} -> {dst:22s} {len(html):6d} bytes")
        if leftovers:
            print("    UNRESOLVED:", leftovers[:5])
    print(f"构建完成：{out_dir}")


def pick_port(start):
    for port in range(start, start + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    sys.exit(f"{start}–{start + 49} 端口都被占用，请用 --port 指定其他端口")


def serve(out_dir, port, open_browser):
    class QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, fmt, *args):  # 保持控制台干净
            pass

    handler = functools.partial(QuietHandler, directory=str(out_dir))
    httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"预览地址：{url}")
    print("按 Ctrl+C 停止服务。")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        httpd.server_close()


def main():
    parser = argparse.ArgumentParser(description="本地构建并预览 μTracker 介绍网站")
    parser.add_argument("--port", type=int, default=8900, help="监听端口（默认 8900，被占用自动顺延）")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="构建输出目录")
    parser.add_argument("--no-open", action="store_true", help="不自动打开浏览器")
    parser.add_argument("--build-only", action="store_true", help="只构建，不启动服务")
    args = parser.parse_args()

    if not SRC.is_dir():
        sys.exit(f"找不到站点源码目录：{SRC}")

    build(args.out)
    if args.build_only:
        return
    serve(args.out, pick_port(args.port), not args.no_open)


if __name__ == "__main__":
    main()
