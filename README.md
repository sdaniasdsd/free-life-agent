![Free Life Agent · 从候选试演到执行反馈](docs/decision.svg)

# Free Life Agent

[![CI](https://github.com/sdaniasdsd/free-life-agent/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/sdaniasdsd/free-life-agent/actions/workflows/test.yml)
[上手演示](#上手演示) · [接入模型](#接入模型) · [训练与扩展](#训练与扩展) · [运行边界](#运行边界)

**如果让 Agent 先试一次，它还会做同样的选择吗？**

Free Life Agent 把一次决策拆开给你看。语言模型提出最多三个动作，程序在本地 JSON 世界的副本里逐个试演。打开控制台，你可以对照每个候选的预测风险、试演结果和最终选择，再看这次经历怎样影响下一轮训练。

适合想研究智能体记忆、动作选择和在线学习的开发者。支持终端与 Web，CPU 即可运行。离线演示无需 API Key。

## 上手演示

Windows 可双击 `Demo.cmd`，完成依赖安装后打开 [本地控制台](http://127.0.0.1:8766)。首次安装会下载 PyTorch。按 Ctrl+C 停止服务。

喜欢终端？在 Python 3.10+ 的虚拟环境里执行以下命令，推荐 Python 3.11。

```sh
git clone https://github.com/sdaniasdsd/free-life-agent.git
cd free-life-agent
python -m pip install .
pfc --demo --session observatory
```

**试试把日落留在世界里。** 逐行输入以下内容。演示使用固定规划器，会尝试把每条消息写入 `last`，无需联网调用模型。

```text
日落
/world
/mode dry-run
星空
/world
/stats
```

第二次查看时，`last` 仍是「日落」。你已经试过写入「星空」，但没有提交。再看 `/stats`，训练器收到了两轮经历。输入 `/exit` 退出，运行 `pfc --demo --web --session observatory`，即可在控制台继续查看这个世界。

## 一次选择背后

| 想观察什么 | 在哪里看 |
| --- | --- |
| 哪些经历被重新想起？ | PFC 根据当前输入检索历史记忆，内部状态会影响召回条数。 |
| 哪个动作最可能失败？ | 本地小网络对各个候选预测失败概率、状态变化概率和大小变化。 |
| 预测和试演冲突时听谁的？ | 默认 `drive` 按规则和试演结果排序。切到 `hybrid-veto` 后，两项概率也参与评分。 |
| 哪些东西会留下来？ | 本地保存经历和世界快照。重启后按历史预热，外部语言模型的权重保持不变。 |

## 接入模型

在同一终端设置下列环境变量。只使用你信任的服务。地址填到 /v1，客户端自动追加 /chat/completions。远程地址使用 HTTPS，本机服务支持 HTTP。模型需要能返回符合提示的 JSON。

**PowerShell**

```powershell
$env:PFC_API_BASE = "http://127.0.0.1:8000/v1"
$env:PFC_MODEL = "your-model-id"
$env:PFC_API_KEY = [System.Net.NetworkCredential]::new("", (Read-Host "API Key" -AsSecureString)).Password
pfc --session lab
```

**Bash**

```bash
export PFC_API_BASE="http://127.0.0.1:8000/v1"
export PFC_MODEL="your-model-id"
read -rs -p "API Key: " PFC_API_KEY
export PFC_API_KEY
pfc --session lab
```

将示例地址和模型 ID 换成服务实际值。无需鉴权的本机服务可将密钥设为 local。多模型用英文逗号隔开，核心支持按列表回退。所有模型共用同一个 API 地址及密钥。外壳只读显式环境变量，不读取 Kit 的网关凭据。

## 使用方式

| 命令 | 用途 |
| --- | --- |
| `pfc --demo --web` | 离线演示控制台 |
| `pfc --web --session lab --port 8766` | 已配置模型的控制台，默认暂停自主循环 |
| `pfc --session lab -p "记录今天的计划"` | 单次执行，输出 JSON |
| `pfc --mode dry-run` | 试演，仍会记录经历并更新训练 |
| `pfc --mode hybrid-veto` | 让网络预测参与候选排序 |
| `python -m pfc_agent --help` | 无需使用 pfc 快捷命令 |

终端输入 `/help`、`/world`、`/history`、`/model`、`/mode`、`/stats`、`/train 10`、`/step` 或 `/exit`。默认 drive 依赖规则与试演评分，网络同步训练。自主循环可能持续产生 API 费用。

## 训练与扩展

启动 Web 后，接口仅供本机访问。请使用 127.0.0.1 和启动端口。下面的示例可在 Python 中执行。

```python
from urllib.request import Request, urlopen
import json

base = "http://127.0.0.1:8766"
print(json.load(urlopen(base + "/api/metrics")))
req = Request(base + "/api/train", data=b'{"steps": 10}',
              headers={"Content-Type": "application/json"})
print(json.load(urlopen(req)))
```

| 方法与路径 | 行为 |
| --- | --- |
| GET /api/health | 工作线程、当前阶段和演示标记 |
| GET /api/metrics | 步数、真实样本数、候选样本数及最新训练记录 |
| POST /api/train | 从回放池追加 1–100 步，样本不足 4 条返回 need_four_samples |
| GET /state | 当前世界、历史、候选及训练曲线，包含会话内容 |
| POST /event | 兼容 Kit 事件，示例 `{"type":"input","text":"你好"}`，异步入队 |

训练仅更新本地小网络。会话保存在 `~/.pfc-agent/{demo或live}/会话名/`，可通过 PFC_HOME 更改根目录。SQLite 保存经历，重启时按历史重新预热，未保存优化器或手动训练的完整权重。每个进程只绑定一个会话，同一会话避免多个进程并写。新会话从空世界开始。

## 运行边界

- 动作范围限于进程内 JSON 世界。外壳仅允许空动作、顶层字面量写入和简单读取，例如 `world['note'] = 'hello'` 与 `result = world['note']`。不提供终端、文件或浏览器工具。
- 保留原始核心的评分与训练机制。blocked 标记不保证取消执行，模型回复也不保证提交成功。请以实际状态与失败字段为准。
- 仅在可信本机环境运行。控制台无账户认证，请勿暴露到公网。不要直接启动 core.server，这会绕过外壳的限制与配置。
- 真实模式会将用户输入、部分历史、记忆及世界摘要发送至指定服务。日志和数据库未加密，请勿放入公开仓库。
- 演示不包含私人轨迹、外部基准数据或预训练权重。没有已验证的人类水平评分。

## 开发

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```

`pfc_agent/core/` 保留 Kit 的原始运行源码和网页。命令分发在 `pfc_agent/__main__.py`，会话、动作限制、Windows 管道编码适配和 Web 接口在 `pfc_agent/runtime.py`。测试使用临时数据库和本机模拟模型服务。详见 [来源与许可说明](NOTICE.md)。
