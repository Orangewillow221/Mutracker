#!/usr/bin/env python3
"""One-command local preview of the μTracker intro site.

Usage:
    python devdocs/preview.py                 # build and serve, default http://127.0.0.1:8900/
    python devdocs/preview.py --port 9000     # pick a port (falls through automatically if busy)
    python devdocs/preview.py --no-open       # start the server without opening a browser
    python devdocs/preview.py --build-only    # build only, do not start the server

Dependencies (one-time install, with the python running this script):
    python -m pip install libsass python-liquid markdown pyyaml

Note: this machine has no Ruby/Jekyll, so the GitHub Pages rendering pipeline
(Liquid + a kramdown subset + SCSS) is reproduced in Python: docs/ is built into a
temporary directory and then served statically.
Local preview only: no file under docs/ is modified and the build output never enters the repo.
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

# Build output directory (not committed); the page list mirrors GitHub Pages' paths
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
            "Missing dependencies: %s\nInstall them first:\n  %s -m pip install %s"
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
    # Local preview is served from the server root, so strip GitHub Pages' /Mutracker prefix
    site["baseurl"] = ""
    site["url"] = ""

    env = Environment(loader=FileSystemLoader([str(SRC / "_includes"), str(SRC / "_layouts")]))

    def render(text, ctx):
        # Jekyll allows unquoted include names; python-liquid requires quotes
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
    print(f"Build complete: {out_dir}")


def pick_port(start):
    for port in range(start, start + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    sys.exit(f"Ports {start}-{start + 49} are all in use; pick another one with --port")


def serve(out_dir, port, open_browser):
    class QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, fmt, *args):  # keep the console clean
            pass

    handler = functools.partial(QuietHandler, directory=str(out_dir))
    httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"Preview URL: {url}")
    print("Press Ctrl+C to stop the server.")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        httpd.server_close()


def main():
    parser = argparse.ArgumentParser(description="Build and preview the μTracker intro site locally")
    parser.add_argument("--port", type=int, default=8900, help="Listen port (default 8900; auto-increments when busy)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Build output directory")
    parser.add_argument("--no-open", action="store_true", help="Do not open the browser automatically")
    parser.add_argument("--build-only", action="store_true", help="Build only, do not start the server")
    args = parser.parse_args()

    if not SRC.is_dir():
        sys.exit(f"Site source directory not found: {SRC}")

    build(args.out)
    if args.build_only:
        return
    serve(args.out, pick_port(args.port), not args.no_open)


if __name__ == "__main__":
    main()
