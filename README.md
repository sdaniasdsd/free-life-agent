![Free Life Agent · 行动、记忆与下一轮](docs/life-loop.svg)

# Free Life Agent

[![CI](https://github.com/sdaniasdsd/free-life-agent/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/sdaniasdsd/free-life-agent/actions/workflows/test.yml)
[启动自主循环](#启动自主循环) · [接入模型](#接入模型) · [训练与扩展](#训练与扩展) · [运行边界](#运行边界)

**当你不再发消息，智能体接下来会做什么？**

Free Life Agent 是一个探索持续自主行动的智能体项目。开启自主循环后，即使没有新消息，它也会回看最近的经历，读取自己留下的世界状态，决定下一步做什么。你可以随时加入对话，也可以离开，让它继续。

我们想观察的是，一段经历能在多大程度上改变它接下来的行动。它会接着完成上次没做完的事吗？遇到失败后，会换一种办法，还是反复做同一个选择？

## 启动自主循环

在 Python 3.10+ 的虚拟环境中安装，推荐 Python 3.11。

```sh
git clone https://github.com/sdaniasdsd/free-life-agent.git
cd free-life-agent
python -m pip install .
```

1. [配置语言模型](#接入模型)，运行 `pfc --web --session lab`，打开 [本地控制台](http://127.0.0.1:8766)。
2. 点击 **恢复自主**。可以先不发消息，观察它从空白世界开始的前几轮。每轮正常结束后，默认等待约 15 秒再开始下一轮。
3. 中途给它一个方向，例如「在这个世界里维护一份观察日志，记下每轮有哪些变化」。停止输入，看看后续几轮是否延续了这个方向。

**关闭网页不会暂停自主循环。** 只要本地服务仍在运行，循环就会继续请求模型，可能持续产生费用。点击 **暂停自主** 可停止后续自动轮次，在服务终端按 Ctrl+C 可结束进程。重新启动同一会话会载入历史和世界快照，需要再次开启自主循环。

<details>
<summary>没有 API Key？先离线看看循环如何运行</summary>

运行 `pfc --demo --web --session lab`，或在 Windows 双击 `Demo.cmd`。打开控制台并点击 **恢复自主**。演示采用固定动作，无消息时只读取世界，收到消息时尝试写入 `last`。可以验证周期调度和状态保存，自主选择动作需要接入语言模型。

</details>

## 上一轮怎样进入下一轮

**回忆。** 没有新消息时，系统用上一轮的意图检索相关记忆。语言模型同时收到最近几轮的记录、内部状态和世界摘要。

**行动。** 模型提出最多三个候选动作。程序在本地 JSON 世界的副本上试演，再选择一个执行。默认 `drive` 依据规则和试演结果排序。`hybrid-veto` 还会考虑小网络预测的失败概率和状态变化概率。

**反馈。** 系统记录执行结果，更新内部状态和本地预测网络。下一轮能看到这次动作留下的变化。持续运行提供了观察长期行为的机会，能否保持目标、避免重复，仍是这个项目在研究的问题。

## 接入模型

在同一终端设置下列环境变量。只使用你信任的服务。地址填到 /v1，客户端自动追加 /chat/completions。远程地址使用 HTTPS，本机服务支持 HTTP。模型需要能返回符合提示的 JSON。

**PowerShell**

```powershell
$env:PFC_API_BASE = "http://127.0.0.1:8000/v1"
$env:PFC_MODEL = "your-model-id"
$env:PFC_API_KEY = [System.Net.NetworkCredential]::new("", (Read-Host "API Key" -AsSecureString)).Password
pfc --web --session lab
```

**Bash**

```bash
export PFC_API_BASE="http://127.0.0.1:8000/v1"
export PFC_MODEL="your-model-id"
read -rs -p "API Key: " PFC_API_KEY
export PFC_API_KEY
pfc --web --session lab
```

将示例地址和模型 ID 换成服务实际值。无需鉴权的本机服务可将密钥设为 local。多模型用英文逗号隔开，核心支持按列表回退。所有模型共用同一个 API 地址及密钥。外壳只读显式环境变量，不读取 Kit 的网关凭据。

启动后打开 [本地控制台](http://127.0.0.1:8766)，点击 **恢复自主**。

## 使用方式

自主循环由 Web 服务驱动。终端交互模式按输入运行，输入 `/step` 可手动触发一轮。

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
- 演示不包含私人轨迹、外部基准数据或预训练权重。当前版本没有进程守护或断电自启动机制，也未验证长期无人值守的稳定性。

## 开发

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```

`pfc_agent/core/` 保留 Kit 的原始运行源码和网页。命令分发在 `pfc_agent/__main__.py`，会话、动作限制、Windows 管道编码适配和 Web 接口在 `pfc_agent/runtime.py`。测试使用临时数据库和本机模拟模型服务。详见 [来源与许可说明](NOTICE.md)。
