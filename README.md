# Hugging Face 热点模型与算子

每次运行从 Hugging Face 重新抓取 27 个主任务的公开榜单，按原选榜规则筛选并排序 4,000 个模型。程序使用同一份名单生成 Excel 和双页 HTML。算子分析读取配置和固定版本源码，无需 GPU。

## 新电脑安装

使用 Python 3.12（含 pip 和 venv）。解压源码包并在项目目录中运行。

**Linux**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install .
```

**Windows（PowerShell）**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install .
```

**macOS（Apple Silicon）**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install .
```

## 每月运行

Linux 和 macOS 运行 `.venv/bin/python -m model_analysis`。Windows 运行 `.\.venv\Scripts\python.exe -m model_analysis`。每次使用同一条命令，榜单来自执行当天的 Hub 抓取。

默认在当前目录下创建 `results/YYYY-MM-DD/`（北京时间）。同日重复运行会使用带序号的新目录。可以用 `--output 目录` 指定位置。

成功后结果目录仅包含：

| 文件 | 内容 |
|---|---|
| `model_list.xlsx` | 4,000 个模型、优先代表、入选口径 |
| `report.html` | 模型排序、五场景 Top 10、谱系以及热点算子 |

直接在浏览器打开 HTML。模型页的三种排序与 Top 10 联动，各场景按架构家族去重。热点页的覆盖率以有确认计数的模型为分母，源码展开次数按已确认入口累计。

采集需要访问 Hugging Face。若环境配置了 `HTTP_PROXY` 或 `HTTPS_PROXY`，程序沿用现有代理设置。HTTP 缓存位于当前目录的 `.cache/model-analysis/`，仅用于复用元数据与源码。每次榜单候选仍重新请求。

如果出现 `page_request_failed`，报错会显示任务、页码及 HTTP 状态或连接错误。Linux 和 macOS 可在运行程序的同一终端检查 Hugging Face API 是否可访问。

```bash
curl -sS --max-time 15 -o /dev/null -w 'HTTP %{http_code}\n' 'https://huggingface.co/api/models?pipeline_tag=image-text-to-text&limit=1'
```

## 源码目录

```text
model_analysis/
  data/scope_reviews.json   按仓库和提交做的范围复核
  templates/report.html    自包含报告模板
  *.py                     抓取、选榜、谱系、算子分析及入口
tests/                     自动化回归测试
pyproject.toml             安装配置与固定依赖
```
