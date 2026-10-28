# 机器人视觉服务（v2）

把机器人摄像头画面变成三类实时信息，发到该机器人的 Room：

1. **画面里每个人的坐标**（人体框、人脸框、稳定编号、认出的姓名），每帧一条；
2. **注视目标**：默认看最大的脸，大脑可以通过 HTTP 指定“看张三”；
3. **画面观察**：结构化的 `observations`（每个人的称呼、位置、穿着、在做什么、手里拿着什么、表情、是否被注视，以及环境、物品、变化）和逐人一句的 `description`，全部来自**同一帧**，按大脑的 `visualllm` v2 格式每秒发送，由大脑侧大模型二次生成口语；
4. **视觉意图**：用户说“你看看左边有什么”时，大脑在 `reb_main` 发 `vision.intent`，视觉端取一帧合格画面，用阿里云 `qwen3.8-flash`（或本地模型）写一段细致的描述，认出的人带上姓名，发回 `reb_main`。

大脑（AnnieHarbor）负责听懂用户、对话和决定意图；本服务只做视觉，不接 ASR、不接对话 LLM。v1 代码保留在 `v1-baseline` 标签。

## 架构

```mermaid
flowchart LR
    CAM[机器人摄像头] --> SND[camera_sender<br/>FFmpeg MJPEG → LiveKit]
    SND --> LK[(LiveKit)]
    LK --> SRC[帧源<br/>只保留最新帧]
    SRC --> PER[感知流水线<br/>YOLO人体+跟踪 → 同帧人脸ROI → 识别 → 关联]
    PER --> GAZE[注视控制<br/>默认最大脸 / look_at锁定]
    PER --> DESC[描述服务<br/>同帧快照 → LM Studio]
    PER --> INT[视觉意图<br/>按需取一帧 → 阿里云 / 本地]
    GAZE --> OUT1[vision.people + 兼容人脸/手势]
    DESC --> OUT2[visualllm v2]
    OUT1 --> R1[(roomvN/reb_visualdata)]
    OUT2 --> R2[(roomvN/reb_visualllm)]
    BRAIN[大脑 AnnieHarbor] -- HTTP look_at / 人脸管理 --> API[HTTP API]
    API --> GAZE
    LM[(LM Studio<br/>minicpm-v-4.6@f16)] <--> DESC
    R3[(roomvN/reb_main)] -- vision.intent --> INT
    INT -- vision.intent.result --> R3
    ALI[(阿里云百炼<br/>qwen3.8-flash)] <--> INT
```

详见[架构说明](docs/架构说明.md)。

## 快速开始（Windows）

```bat
git clone https://github.com/27445688/standalone_vision.git
cd standalone_vision
scripts\setup_windows.bat
scripts\check_windows.bat
```

`setup_windows.bat` 会自动下载缺失的模型（模型不在仓库里）。然后按场景二选一启动：

| 脚本 | 画面来源 | 用途 |
| --- | --- | --- |
| `scripts\start_camera_dev.bat` | 本机摄像头，直接读取，不经 LiveKit | 开发测试，默认 720p 30 帧，弹出预览窗口（按 q 或 Esc 退出） |
| `scripts\start_stream.bat` | 从 LiveKit 拉机器人的画面，不开本机摄像头 | 实际运行；预览窗口先显示等待界面，推流一到自动显示处理后的画面（`set PREVIEW=0` 不开窗口） |

- 两个脚本启动前都会补下载缺失模型并执行自检；结果都发到该机器人的 Room。
- 换机器人：在脚本后加机器人名，例如 `scripts\start_stream.bat B`（读取 `config\deployment.json` 中的 `robots.B`）。
- 无人值守：`scripts\start_supervised_windows.bat`（拉流模式，自动重启），日志在 `runtime_state\<机器人>\logs`；控制台提示当前状态（例如“没人推流”），关闭预览窗口即全部停止。
- 停止：`scripts\stop_windows.bat` 停掉本机所有视觉服务（含无人值守的监督进程）；同一台机器人只能运行一个实例，端口被占用时启动会直接报错。
- 视觉意图用阿里云模型：先在视觉主机上 `setx DASHSCOPE_API_KEY "sk-…"` 并重开命令行窗口（见[部署运维](docs/部署运维.md)）；没设置时自动改用本地模型。
- 机器人画面需要由摄像头所在电脑推到 LiveKit：那台执行 `scripts\setup_windows.bat camera`，再运行 `.venv\Scripts\python.exe -m camera_sender --robot A`。

启动后用浏览器打开 `http://<视觉主机>:8766/`（机器人 B 为 8767），能实时看到发往各房间的每类消息：连接状态、画面描述、人员坐标示意图、注视人脸、手势、视觉意图结果，以及每类最近 20 条原始 JSON。

部署细节见[部署运维](docs/部署运维.md)。

## 配置：地址只改一处

| 文件 | 内容 |
| --- | --- |
| `config/deployment.json` | Room 服务器、每台机器人的房间名/摄像头身份/HTTP 端口、LiveKit、LM Studio 地址、摄像头参数 |
| `config/vision.json` | 算法参数（检测阈值、人脸、注视、表情、手势、描述、注册） |

所有房间地址由 `room_server.url`、机器人的 `room` 和通道名拼出来，例如 `ws://192.168.1.47:8090/robot/roomv2/reb_visualdata`。改服务器或房间名只改这个文件，脚本里没有任何地址。两个文件都会严格校验，写错字段名会在启动时报错。见[配置说明](docs/配置说明.md)。

## 对外接口一览

| 方向 | 内容 |
| --- | --- |
| → `reb_visualdata` | `vision.people`（全员，每帧）；`vision.perception kind=face`（注视目标，v1 格式）；`vision.perception kind=gesture`（单指手势，v1 格式） |
| → `reb_visualllm` | `visualllm` v2：`description` + `facts`（每 1 秒一条，大脑接收 10 秒后自动失效） |
| HTTP（无鉴权） | `POST /api/vision/look_at`、`POST /api/vision/release_gaze`、`GET /api/vision/state`、`GET /api/face/people`、人脸注册/删除/取消、`GET /health` |

字段与示例见[接口说明](docs/接口说明.md)。

## 与 v1 相比

| 变化 | 说明 |
| --- | --- |
| 不再订阅 `reb_main` | 不解析 ASR，也不接收 `vision.command`；“看谁”由大脑调用 HTTP `look_at` |
| 新增 `vision.people` | 画面中所有人，人体与人脸来自同一帧 |
| 人脸 v1 消息 | 格式不变；内容改为“注视目标”的脸（默认仍是最大脸） |
| 不再发送 `kind=object` | 物体只出现在描述的 `facts` 里 |
| 画面观察 | 并入主进程，与人员同帧绑定；结构化 `observations` + 逐人一句 `description`；部署机实测每轮约 0.6–0.9 秒，画面到发出约 1.0–1.3 秒；LM Studio 不可用时仍发送姓名、位置和物品 |
| 删除的能力 | 开放词汇找物（YOLOE）、指向/手持引用、运动抢占、任务优先级系统、旧 Attention |
| 房间 | 默认 `roomv2`（机器人 A），与大脑一致；v1 发往的是 `room` |
| HTTP 鉴权 | 取消令牌，局域网内直接调用 |

## 开发与测试

```bash
python -m unittest discover -s tests -t .
```

共 243 项（2026-10-28，macOS CPU）：配置、命令行与模型清单、注视、消息与事实、描述服务、视觉意图（协议、编号框与人名绑定、阿里云客户端、取帧/截止/降级/抢占）、发布器、帧源、HTTP、感知流水线与身份保持、主循环与预览、人脸库生命周期、表情、手势、推流参数、监督进程，另有一项真实模型端到端测试（依赖缺失时自动跳过）。Windows 上已跑通安装和自检（YOLO 在 `cuda:0`）；尚未在真实摄像头、真实 Room 上验证。

## 文档

| 文档 | 内容 |
| --- | --- |
| [架构说明](docs/架构说明.md) | 模块、线程、逐帧流程、失败行为、实测耗时 |
| [接口说明](docs/接口说明.md) | Room 消息与 HTTP 接口的字段、示例、错误码 |
| [配置说明](docs/配置说明.md) | 两个配置文件的全部字段 |
| [部署运维](docs/部署运维.md) | 安装、模型、启动、监督、健康检查、排障 |
| [大脑与视觉对接方案](docs/大脑与视觉对接方案.md) | 与 AnnieHarbor 的分工与后端待办 |
| [方案设计](docs/方案设计_实时人员坐标与绑定画面描述.md) | 重建依据、MiniCPM 实测、产品评估 |
| [docs/history](docs/history) | v1 审计、P0 任务拆分（已在 v2 完成） |
