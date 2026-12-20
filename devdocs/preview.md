# 本地预览指引（μTracker 介绍网站）

本机没有 Ruby / Jekyll，`devdocs/preview.py` 用 Python 复刻 GitHub Pages 的渲染流程
（Liquid + Markdown + SCSS），把 `docs/` 构建到 `~/.cache/mutracker-preview` 并启动静态服务器。
它不会修改 `docs/` 里的任何文件，构建产物也不进仓库。

## 1. 前置条件

需要一个装有以下 Python 包的解释器：

```bash
# 当前机器上 mutracker_web 环境已装好，可跳过
/mnt/vdc1/zichen_liu/miniconda3/envs/mutracker_web/bin/python -m pip install libsass python-liquid markdown pyyaml
```

> 如果换成别的 python 运行，脚本会检测缺失包并打印对应安装命令，不会静默失败。

## 2. 启动

```bash
cd /mnt/vdc1/zichen_liu/trackanypoint
/mnt/vdc1/zichen_liu/miniconda3/envs/mutracker_web/bin/python devdocs/preview.py
```

启动后会打印预览地址并尝试自动打开浏览器：

```
预览地址：http://127.0.0.1:8900/
按 Ctrl+C 停止服务。
```

浏览器没自动弹出来（例如无图形界面）时，手动访问该地址即可。

## 3. 常用参数

| 参数 | 说明 |
|---|---|
| `--port 9000` | 指定端口，默认从 8900 起；端口被占用会自动顺延到下一个可用端口 |
| `--no-open` | 只起服务，不自动打开浏览器 |
| `--build-only` | 只构建、不启动服务，用于检查渲染是否报错 |
| `--out DIR` | 自定义构建输出目录（默认 `~/.cache/mutracker-preview`） |

示例：

```bash
# 服务器上没有浏览器时
python devdocs/preview.py --no-open

# 换端口
python devdocs/preview.py --port 9000

# 只验证构建
python devdocs/preview.py --build-only
```

## 4. 页面路径

| 页面 | 地址 |
|---|---|
| 首页 | `http://127.0.0.1:8900/` |
| Approach | `http://127.0.0.1:8900/Method/` |
| Gallery | `http://127.0.0.1:8900/Gallery/` |
| Tutorial | `http://127.0.0.1:8900/Tutorial/` |
| Datasets | `http://127.0.0.1:8900/Datasets/` |

## 5. 停止

在运行脚本的终端按 `Ctrl+C`。

## 6. 修改后如何生效

脚本每次启动都会重新构建，**不会监听文件变化**。改完 `docs/` 下的内容后，按 `Ctrl+C`
停掉再重新运行一次即可。

## 7. 常见问题

**端口被占用**：直接重新运行，脚本会自动寻找下一个可用端口并以打印出的地址为准
（8900 上可能还挂着一个旧预览进程）。

**提示缺少依赖**：按脚本输出的命令，用同一个 python 解释器安装后再运行。

**页面无样式 / 图裂**：确认是从 `docs/` 目录构建的（脚本已固定路径），并检查终端是否打印
`构建完成`；`--build-only` 能看到每个页面的字节数与是否存在未解析的 Liquid 残留。
