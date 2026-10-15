# 单摄像头视觉感知与独立画面描述

代码核对日期：**2026-10-15**。本文只描述本目录实际实现，不推断相邻版本的行为。历史审计、修复记录与测试保留当时结论；当前依据见[代码与文档核对记录](docs/代码与文档核对记录.md)，全部文档的“当前/历史”划分见[文档索引](docs/README.md)。

项目实现人脸检测/身份、人体与物体跟踪、手势/指向、类别内目标选择、所选人脸表情、人脸管理HTTP，以及独立的LM Studio画面描述。默认部署包含**摄像头发布、Unified感知、Visual LLM描述三个进程**。LiveKit服务器、WebSocket房间服务、ASR、真实说话人定位和机器人动作执行由外部提供。

## 阅读入口

| 文档 | 内容 |
| --- | --- |
| [架构与实现](docs/统一单摄像头架构.md) | 进程/线程、代码地图与包依赖、真实逐帧调用链、调度、任务与停止语义、旧链路清单 |
| [架构审计与优化方案](docs/架构审计与优化方案.md) | 文档勘误、重复逻辑、业务偏离（已复现）、解耦评估、分阶段优化方案 |
| [P0视觉对接任务](docs/P0视觉对接任务.md) | 视觉端对接大脑的P0任务、改动点与验收 |
| [大脑对接方案](docs/大脑与视觉对接方案.md) | 与AnnieHarbor大脑的接口协作方式、协议缺口与双方改动 |
| [新方案设计](docs/方案设计_实时人员坐标与绑定画面描述.md) | 全员实时坐标＋与人脸同帧绑定的描述JSON、MiniCPM调用与延迟实测、重建取舍 |
| [注意力与目标追踪](docs/视觉注意力与目标追踪方案.md) | 最大脸、快速人物、独立任务、actor、停止和二维引用 |
| [视觉描述链路](docs/视觉描述链路.md) | 独立订阅、采样/推理/发布、LM Studio协议及配置限制 |
| [人脸HTTP接口](docs/人脸HTTP接口.md) | 鉴权、注册/删除/取消、状态查询与提交语义 |
| [全量物体预览](docs/全量物体预览.md)、[指向射线预览](docs/指向射线预览.md) | 本地预览与真实输出的区别 |
| [代码与文档核对记录](docs/代码与文档核对记录.md) | 旧描述纠正、代码证据、本次验证及待改进事项 |
| [接入速查](订阅信息.txt) | 地址、精简消息与命令示例 |

## 实际数据流

```mermaid
flowchart LR
    C[摄像头] --> S[sender.py / FFmpeg MJPEG]
    S --> LK[外部 LiveKit]
    LK --> U[Unified 独立订阅 / 最新帧]
    U --> B[全局帧预算 / 主线程阶段调度]
    B --> O[Object / 人体与物体]
    B --> F[Face / 使用未过期人体缓存]
    B --> G[Gesture / 共享手势]
    F --> E[所选脸 / 后台表情]
    O --> P[各类别独立结果槽位]
    F --> P
    G --> P
    E --> P
    P --> VD[外部 reb_visualdata]
    CMD[外部 reb_main / ASR与命令] --> U
    HTTP[HTTP管理与状态] --> U
    LK --> V[Visual LLM 独立订阅]
    V --> M[外部 LM Studio]
    M --> V
    V --> VL[外部 reb_visualllm]
```

Unified的Gesture、Object、Face主要推理在一个主线程执行。`GlobalInferenceScheduler`默认每个源帧最多选一个阶段；Face取最近且仍有效的Object人体框，**没有同帧保证**。默认85%时间份额按Face/Object/Gesture的25%/45%/30%分配，目标频率随滚动耗时调整。首个到期阶段即使超过帧预算也可执行，因此不是硬延迟上限，也不是固定FPS承诺。

人脸优先在源分辨率的人体上半身ROI检测。全部ROI失败时默认延后到下一Face周期单独做分析图全帧检测；无有效人体则直接全帧回退。**ROI成功后没有周期性全图补搜。** 分析图上限1280×720，等比缩小且不放大，输出框映射回源图。

Face从fresh、tracked且未过期的有效源图整数框中选面积最大者，同面积才保留当前脸。姓名、点名、对话、质量和移动不改变排序：`track_face`带`name`/`reference=speaker|pointing`时，发布的仍是最大脸，HTTP状态在“有任意脸”时即为`found`。Face停止/全局停止生效且**没有超时**，必须再收到`track_face`才恢复。Object独立选择目标：没有显式任务时不发布环境物体，但可信背景运动补偿下确认的快速人物（输出`person`）或快速移动的普通物体会临时发布。两路可以同时非空，最终由外部执行端选路。

## Windows启动

在项目根目录执行。安装脚本面向Python 3.10–3.12 x64，算法环境为`.venv`，采集环境为`.venv-camera`。

```bat
scripts\setup_windows.bat unified attention
scripts\setup_camera_windows.bat
scripts\check_windows.bat
scripts\start_vision_windows.bat
```

`start_vision_windows.bat`读取`deployment`中的两份BAT配置，默认三个进程均启用。启动窗口前先做摄像头配置/FFmpeg预检、Unified模型初始化和VLM模型接口检查；任何启用项检查失败会阻止后续整套窗口启动。**VLM的`--check`会真实请求LM Studio**，并非离线配置检查。暂不使用描述时，可在同一CMD先执行`set ENABLE_VISUAL_LLM=0`。由另一台机器发布视频时执行`set ENABLE_CAMERA_PUBLISHER=0`，避免重复占用`camera-a`。

当前sender默认用FFmpeg/DirectShow请求摄像头原生MJPEG **1920×1080@30**，仅解码最新JPEG并转RGB24交给LiveKit，单轨道、`simulcast=False`，码率上限20Mbps。FFmpeg需位于PATH或由`FFMPEG_EXE`指定；实际档位/FPS以设备和日志为准。

可选`scripts\start_supervised_windows.bat`与常规窗口模式二选一。监督器管理camera、Unified、visual_llm三个子进程，Unified关闭预览，日志存于`runtime_state/logs`；退出重启默认每子进程5次/5分钟，**任一子进程耗尽预算时监督器会停止全部子进程**；Unified启动/HTTP/主循环卡死容忍90秒。HTTP 503本身不触发重启，VLM主要检查进程存活，监督模式不启动旧Attention。

诊断与预检：

```bat
.venv\Scripts\python.exe -B scripts\camera_launch.py --check
.venv\Scripts\python.exe -B scripts\check_runtime_environment.py --profile unified --warn-only
.venv\Scripts\python.exe receiver.py --url ws://192.168.1.13:7880
```

`camera_launch.py --check`只检查配置和FFmpeg路径，不打开相机/网络。`check_windows.bat`及Unified `--check-models`会初始化模型，可能下载模型、修复/训练人脸索引，不是只读检查；也不覆盖懒加载YOLOE首次实际查询。`receiver.py`是独立验流工具，生产Unified不依赖它。

## 配置归属与默认地址

| 配置 | 归属 |
| --- | --- |
| `deployment/windows_camera_sender.env.bat` | 摄像头设备、采集后端、尺寸/FPS、LiveKit编码上限 |
| `deployment/vision_server.env.bat` | BAT启动开关、LiveKit和命令/结果房间地址 |
| `unified_runtime/config.json` | Unified输入、分析尺寸、调度、融合、关注、表情、HTTP、输出 |
| `visual_llm_runtime/config.json` | VLM自己的room/source身份、模型、采样、描述有效期和输出 |
| `face_runtime/config.json` | Face后端、识别/跟踪阈值、图库、注册采样 |
| `object_runtime/config.json` | YOLO26n、ByteTrack、按需YOLOE/MobileCLIP及目标解析 |
| `gesture_runtime/config.json` | MediaPipe、多手、单指与指向参数 |
| `attention_runtime/config.json` | 旧AttentionGazeArbiter，当前`enabled=false` |
| `avoidance.json` | 内部面积证据，不进入默认精简消息 |

| 通道 | 默认配置值 |
| --- | --- |
| LiveKit | `ws://192.168.1.13:7880`，room=`robot-test`，source identity=`camera-a` |
| sender轨道名 | `native-source`；接收器按identity和视频类型过滤，不按轨道名过滤 |
| 命令/ASR | `ws://192.168.1.47:8090/robot/room/reb_main` |
| 感知结果 | `ws://192.168.1.47:8090/robot/room/reb_visualdata` |
| 画面描述 | `ws://192.168.1.47:8090/robot/room/reb_visualllm` |
| LM Studio | `http://192.168.1.47:1234/v1/chat/completions`，`minicpm-v-4.6` |
| HTTP | `0.0.0.0:8766`，本机访问`http://127.0.0.1:8766` |

这些是默认值，不代表服务已在线。8090命令/结果房间和7880 LiveKit各自独立。

BAT把参数传给Python；直接执行Python不会自动读取BAT默认值。Unified CLI覆盖相应JSON，命令订阅器还优先使用`ROOM_COMMAND_URL`环境变量。**VLM启动脚本/监督器只传LiveKit URL和输出URL，`LIVEKIT_ROOM`、`LIVEKIT_SOURCE_IDENTITY`不会自动同步到VLM**，换房间/发布身份时还需修改VLM JSON。

`processing.scheduling.mode`当前没有模式分派，实际始终构造全局调度器。旧Face/Object配置中的camera、preview、communication不替代Unified设置；旧`VISION_STREAM_URL`不控制当前LiveKit采集。旧JPEG WS入口仍保留在仓库，但不是默认视频链路。

## 对外结果与命令

默认`output.protocol_version=1`，Face/Object每条最多一个源图像素框，无目标为`tracks: []`。下面Face面积比例按1280×960源图计算：

```json
{"type":"vision.perception","kind":"face","tracks":[{"name":"示例姓名","bbox":{"x1":100,"y1":80,"x2":220,"y2":240},"expression":null,"area_ratio":0.015625}]}
{"type":"vision.perception","kind":"object","tracks":[{"label":"cup","bbox":{"x1":320,"y1":260,"x2":400,"y2":380}}]}
{"type":"vision.perception","kind":"gesture","gesture":{"state":"active","active_finger_length_ratio":0.08}}
```

`area_ratio`由最终整数框面积/完整源图面积计算，0～1数值、六位小数精度，不表示距离。只在Face轨迹上提供；无有效框/尺寸不伪造零面积目标。表情不可用为`null`。

Face/Object各自在实际处理周期提交；Object无需等待Face，无目标的Object周期也提交空数组。发布器使用最新槽位，旧提交可被覆盖或过期撤销，**持续提交不等于每条网络必达**，也没有应用层执行ACK。各kind分别更新，不构成原子快照。

v1不含尺寸、帧号、TTL、request/entity ID；可选v2补充接收端观测信息、有效期、来源以及发布会话/序号。无对应观测的clear/到期消息使用null帧字段。当前LiveKit没有源曝光时钟信息，帧号和观测时间来自接收端，不应把`captured_at_ms`字段名理解为真实摄像头曝光时间。

画面描述固定三个字段：

```json
{"type":"visualllm","description":"画面中一名男子站在桌旁。","timestamp":1791500000000}
```

`timestamp`是该帧的接收端观察Unix毫秒时间。每秒重复发布最近完成且观察年龄不超过30秒的描述，不是每秒完成新推理；过期后停止发送，没有清屏事件。描述链路未接入Unified的Object识物、任务actor、健康或状态接口。

命令示例：

```json
{"type":"vision.command","target":"face","action":"track_face","request_id":"req_face_001"}
{"type":"vision.command","target":"object","action":"track_object","query":"杯子","request_id":"req_object_001","tracking_duration_ms":3000}
{"type":"vision.command","target":"visual","action":"clear_tracking","request_id":"req_clear_001"}
```

Context按Face/Object/Gesture分别保存任务、优先级、actor和期限，同类替换/取消/到期仅处理本类，全局stop清全部。活跃同ID同语义重试不续期，不同活动任务需不同request_id。TTL限制受理，`tracking_duration_ms`控制持续期，0/省略表示等待取消或替换。`command_clock_offset_ms`为接收机减来源机时钟；未知偏差时不按抵达时间给旧命令续期。

除结构化`vision.command`外，`reb_main`上的**每条`{"type":"asr"}`都会经关键词路由**：含“停止/取消”等即全局stop；含“书/车/杯/手机”等即物体任务（查询为整句）；含“看”的无类别句子即`track_visual`。这些任务优先级为70，且没有期限。多人在场且没有speaker字段时，指向/手持类命令会被拒为`actor_ambiguous`。详见[追踪方案](docs/视觉注意力与目标追踪方案.md)第2节。

## HTTP与能力边界

管理与`GET /api/vision/state`默认要求Bearer：优先`VISION_FACE_API_TOKEN`，否则正常启动读取/生成`runtime_state/face_api.token`。`GET /health`免鉴权，未就绪为503，检查输入/推理/已配置连接的新鲜状态。

| 接口 | 用途 |
| --- | --- |
| POST `/api/face/register`、GET `/api/face/register/{face_id}` | 注册和进度 |
| POST `/api/face/delete`、GET `/api/face/delete/{face_id}` | 删除和结果 |
| POST `/api/face/cancel`、GET `/api/face/cancel/{face_id}` | 取消注册和结果 |
| GET `/api/vision/state` | 有界任务结果、新鲜实体和交互摘要 |

`face_id`是稳定人员编号，HTTP `request_id`是兼容别名；房间任务`request_id`表示一次任务。202仅代表内存队列受理，须查询完成状态。注册使用staging和后台索引快照，默认总时限120秒、无采样进展30秒；删除通过撤销人员和过滤已有特征完成，文件清理失败可能留下`cleanup_pending`。操作状态落SQLite不等于未完成任务会重启重放，重启会将未完成状态标为`failed/runtime_restarted`。

当前默认Face是YuNet/SFace CPU；可选InsightFace CUDA/CPU后端使用独立索引。表情为EmotiEff ONNX后台worker，CUDA优先、CPU回退，上限分别5/2FPS，只处理最终选中脸，注册期间暂停。

YOLOE提供文本定位，**当前Unified未装配语义识物后端**；独立VLM描述不能替代`identify_object`的后端。二维指向/手持/人脸人体关联不等于声源定位、真实接触或深度判断。旧Attention需要丰富协议，不能直接当作默认精简输出的兼容仲裁层。

## 已知业务风险（2026-10-15）

以下问题已在本机用真实项目类复现，或由调用链直接确认；尚未修改代码。方案与验收标准见[架构审计与优化方案](docs/架构审计与优化方案.md)第6节。

| 问题 | 后果 |
| --- | --- |
| ASR关键词路由过宽，且停止没有超时 | 一句“帮我取消明天的闹钟”就会让机器人此后不再输出人脸，直到收到`track_face` |
| 日常句被转成无期限物体任务 | “我在读书”“手机没电了”让Object进入YOLOE整句查询，且一直持续 |
| 点名/说话人类`track_face`不生效 | 发布最大脸，状态却报`found` |
| 多人场景的指向/手持命令 | 一律`actor_ambiguous` |
| 监督模式下LM Studio不可用 | 约60秒后监督器停止全部子进程 |
| 注册每次全量重训 | 图库变大后注册超时 |

## 本次验证

2026-10-15：未改业务代码。运行`python -B docs/audit/reproduce_2026_10_15_business.py`，在内存中用真实项目类复现上表行为并模拟调度频率（[结果JSON](docs/audit/2026-10-15-business-reproductions.json)）；本次没有重跑完整离线回归，也没有接触设备、房间或模型服务。

2026-10-09：离线回归 **556项通过**（[JSON](docs/audit/2026-10-09-offline-tests.json)），控制台Node回归 **3项通过**，camera配置/FFmpeg预检通过。Unified依赖元数据有6项版本偏差，未调整环境。离线入口排除真实表情ONNX前向；本次没有打开实际摄像头、连接生产房间或验收LM Studio真实模型/机器人动作。完整命令和边界见[核对记录](docs/代码与文档核对记录.md)。
