# 人脸HTTP接口：单版当前实现与提交语义

核对日期：**2026-10-09**，2026-10-15复核并在第6节补充“规模与运维限制”。本文对应本目录实际源码。默认 Unified 配置在 `0.0.0.0:8766` 提供 HTTP 服务；其他机器使用算法机实际 IP。以下示例访问本机 `127.0.0.1`，不代表服务已在本机或远端部署运行。

当前选脸和视觉状态语义见[注意力与目标追踪](视觉注意力与目标追踪方案.md)，本次验证见[核对记录](代码与文档核对记录.md)。[09-07缺陷修复记录](本轮缺陷修复与架构收敛.md)及最大脸字段报告保留历史背景，不作为当前测试结果。

## 1. 鉴权与地址

默认配置 `require_auth=true`。人脸管理的 POST、GET 列表、GET 单项状态，以及 `GET /api/vision/state` 均要求 `Authorization: Bearer <token>`。正常启动时优先读取 `VISION_FACE_API_TOKEN`；没有环境令牌时读取或生成 `runtime_state/face_api.token`。环境令牌优先于已有文件，客户端应使用服务实际采用的令牌。令牌长度不足 24 字符会使启动失败。

`GET /health` 无需鉴权。默认 Unified 的 provider 检查最近视频、推理及启用的命令/输出连接，未就绪返回 503。HTTP 能响应、健康检查 ready，均不能单独证明识别精度或机器人已经执行动作。

在项目根目录内，PowerShell 可先设置调用变量：

```powershell
$visionBase = 'http://127.0.0.1:8766'
$visionToken = $env:VISION_FACE_API_TOKEN
if (-not $visionToken) { $visionToken = (Get-Content -Raw .\runtime_state\face_api.token).Trim() }
$visionHeaders = @{ Authorization = "Bearer $visionToken" }
```

## 2. 字段和身份

| 字段 | 当前语义 |
| --- | --- |
| `face_id` | 稳定人员编号；输入为字符串或整数，输出统一为字符串 |
| `request_id` | 本人脸 HTTP 接口中是 `face_id` 的兼容别名；同时提供时必须相同 |
| `name` | 首次注册需要姓名；编号已有姓名绑定时可省略；普通请求不能把同一编号改绑为另一个人 |
| `samples` | 注册目标样本数，默认 18，接口范围 1–100 |
| `track_id` | 临时画面跟踪 ID，用于固定采样者，不是人员编号 |
| `registered` | API 记录的当前登记状态，不是直接执行一次模型识别的证明 |
| `status_url` | 对应操作的查询路径，客户端应结合服务地址轮询 |
| `deleted` | 删除结果；`true` 表示图库已经提交身份撤销，文件清理结果还需结合 `cleanup_pending` |
| `cleanup_pending` | 剩余文件、索引清理或注册恢复仍需完成；应结合 `error` / `cleanup_error` 判断 |
| `cancel_requested` | 注册状态中已受理取消的标志，不等同于取消已经完成 |
| `cancelled` | 取消操作结果中是否实际取消了目标注册轮次 |

注册、删除可以在未提供编号时按姓名复用或创建编号；客户端应保存响应中的 `face_id`。取消必须提供 `face_id` 或其 `request_id` 别名。取消请求若额外提供姓名，也必须与该编号的绑定一致。

注册、删除、再次注册和取消查询沿用同一个 `face_id`。API 的内部 operation token、cycle 与取消目标 key 区分不同轮次，调用方不提交这些私有字段。迟到的上一轮结果或取消不能完成、取消新一轮注册。房间发起的注册也有引擎生成的私有取消 key，可通过其 `face_id` 使用 HTTP 取消。

房间 `vision.command` 和 `/api/vision/state` 中视觉任务的 `request_id` 通常代表一次命令，含义与人脸 HTTP 的人员编号别名不同。

## 3. 路径和调用

| 方法和路径 | 用途 |
| --- | --- |
| `POST /api/face/register` | 受理注册 |
| `GET /api/face/register` | 注册记录列表 |
| `GET /api/face/register/{face_id}` | 此人员最近一次注册状态 |
| `POST /api/face/delete` | 受理删除或继续未完成的删除清理 |
| `GET /api/face/delete` | 删除记录列表 |
| `GET /api/face/delete/{face_id}` | 此人员最近一次删除状态 |
| `POST /api/face/cancel` | 受理取消该人员当前注册轮次 |
| `GET /api/face/cancel` | 取消记录列表 |
| `GET /api/face/cancel/{face_id}` | 此人员最近一次取消状态 |
| `GET /api/vision/state` | 只读视觉任务结果、交互状态和当前实体 ID |
| `GET /health` | HTTP 与 Unified 运行健康 |

PowerShell 注册与查询：

```powershell
$visionBody = @{ face_id='person_demo_001'; name='示例姓名'; samples=18 } | ConvertTo-Json -Compress
Invoke-RestMethod -Method Post -Uri "$visionBase/api/face/register" -Headers $visionHeaders -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($visionBody))
Invoke-RestMethod -Uri "$visionBase/api/face/register/person_demo_001" -Headers $visionHeaders
```

取消正在排队、采样或建立索引的注册，同时查询取消结果和原注册结果：

```powershell
$visionCancel = @{ face_id='person_demo_001' } | ConvertTo-Json -Compress
Invoke-RestMethod -Method Post -Uri "$visionBase/api/face/cancel" -Headers $visionHeaders -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($visionCancel))
Invoke-RestMethod -Uri "$visionBase/api/face/cancel/person_demo_001" -Headers $visionHeaders
Invoke-RestMethod -Uri "$visionBase/api/face/register/person_demo_001" -Headers $visionHeaders
```

删除与查询：

```powershell
$visionDelete = @{ face_id='person_demo_001' } | ConvertTo-Json -Compress
Invoke-RestMethod -Method Post -Uri "$visionBase/api/face/delete" -Headers $visionHeaders -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($visionDelete))
Invoke-RestMethod -Uri "$visionBase/api/face/delete/person_demo_001" -Headers $visionHeaders
```

Bash 注册示例，`VISION_FACE_API_TOKEN` 须设为算法服务实际令牌：

```bash
curl --header "Authorization: Bearer $VISION_FACE_API_TOKEN" \
  --header 'Content-Type: application/json' \
  --data '{"face_id":"person_demo_001","name":"示例姓名","samples":18}' \
  'http://127.0.0.1:8766/api/face/register'
```

Windows CMD 删除示例，要求 `VISION_FACE_API_TOKEN` 已设置：

```bat
curl.exe -X POST "http://127.0.0.1:8766/api/face/delete" -H "Authorization: Bearer %VISION_FACE_API_TOKEN%" -H "Content-Type: application/json" --data-raw "{\"face_id\":\"person_demo_001\"}"
```

默认生成令牌文件的部署也可使用前面的 PowerShell 读取方式。

## 4. 状态、幂等与管理队列

202 表示操作已受理入队，客户端应轮询对应 `status_url`，直到查到终态。GET 200 表示查到了记录，不代表操作成功。

| 操作 | 活动状态 | 终态 |
| --- | --- | --- |
| 注册 | `queued`、`started`、`progress` | `completed`、`failed`、`cancelled` |
| 删除 | `queued`、`started` | `completed`、`not_found`、`failed` |
| HTTP 取消 | `queued` | `completed`、`failed` |

注册、删除和取消分别保存最近结果。删除后，注册查询仍可能保留此前的 completed；取消查询 completed 也必须结合 `cancelled` 与原注册状态解读。取消受理与最终提交存在先后边界：如果注册已完成提交，处理取消时可以返回 `cancelled=false`，已提交样本会保留。

| 当前条件 | 注册同编号 | 删除同编号 | 取消同编号 |
| --- | --- | --- | --- |
| 注册正在排队、采样或索引处理中 | 200，返回已有操作 | 409 `registration_in_progress` | 202；重复取消通常 200 |
| API 已有注册 completed，且仍登记 | 200，返回已有完成结果 | 202 | 没有活动注册时 409；已有同轮取消结果可幂等返回 |
| 删除进行中 | 409 `deletion_in_progress` | 200，返回已有操作 | 没有活动注册时 409 |
| 删除已完成或确认不存在 | 可受理新注册轮次，仍须有姓名绑定 | 200，返回同轮已有删除结果 | 没有活动注册时 409 |
| 上轮失败或取消 | 可重新提交 | 可重试；`cleanup_pending` 的删除继续清理 | 取决于是否有当前活动注册 |

同一摄像头同时只允许一个注册会话。A 注册时新注册 B 返回 409；删除其他人员 B 仍允许，B 的删除只使用已提交图库，A 的待提交样本保持隔离。对已经登记的人重复 HTTP 注册是幂等请求，不会因为 samples 改变就重新采样；已有身份通过引擎支持的重新采样流程进入新 session 时，原来已提交的身份仍可识别。

Unified 为 HTTP 和房间管理命令设置独立的 **32 项管理队列**；视觉控制队列独立。主循环每轮最多处理 **4 项管理命令**，管理队列保持 FIFO。控制队列的替换与全局 clear 不会清空已经受理的管理工作。管理队列满时返回 503 `command_queue_full`，该次受理记录会回滚，客户端可重试。

管理命令入队有效期为 120 秒；排队过期会终结为 failed/command_expired。HTTP 状态的排队过期检查在受理或查询时触发，引擎执行前也检查过期。202 不表示命令已持久化重放：API 状态写入 SQLite，但执行队列在内存中；进程重启会把旧未终结状态标为 failed/runtime_restarted，不自动重做删除。

其他常见返回值：参数错误或编号冲突 400，鉴权失败 401，状态或取消目标编号不存在 404，已知编号没有活动注册可取消 409。`max_status_entries` 限制列表返回长度，不删除稳定编号记录；重复已受理或已完成操作通常返回 200 并带 `idempotent=true`。

## 5. 注册、取消与期限

新采样先写入图库下 `.registration_staging/<session_id>`。达到目标数量后，注册状态进入 `progress` 且 `phase=indexing`：后台私有模型在临时快照中使用已提交图库加上本次候选样本建立索引。主线程核验源版本后提交、刷新识别状态，再产生 completed。源版本变化最多重试两次；拍够样本不等于已经完成登记。

取消覆盖三个阶段：

- **仍在 queued：** 主循环检查精确操作 token，标记原注册 cancelled，并跳过启动采样；随后完成对应取消操作。
- **正在采样：** owner 终结对应 session，删除本次 staging；原有已提交样本保持有效。
- **正在 indexing：** owner 在安装候选前检查取消标志，取消 worker 并清理本次样本；迟到结果不能安装。正在运行的第三方模型调用可能稍后才退出，取消以状态标记和安装检查生效。

取消自己的上一轮或另一人的注册不会终结当前 session。取消失败若带 `cleanup_pending` / `cleanup_error`，应按返回原因处理，不能仅凭已发送 POST 就认定清理结束。

当前 `face_runtime/config.json` 的 registration 段显式配置：

```json
{
  "timeout_ms": 120000,
  "idle_timeout_ms": 30000
}
```

总期限从引擎开始注册时计算，覆盖采样与 indexing；无进展期限用于采样阶段，成功保存样本时刷新。到期由 owner 下一次轮询终结为 failed，错误分别为 `registration_timeout` 或 `registration_idle_timeout`，并清理本次 staging。主循环在视频断流时仍执行这项轮询。它们是 owner 检查的期限，不是强制中断第三方同步调用的实时定时器；排队有效期与开始后的总期限也不是同一段计时。

## 6. 图库提交、删除与恢复

### 注册提交

注册候选的名称映射与向量存入同一个 NPZ，并带 generation。新格式的 NPZ 是识别索引权威，JSON labels 是兼容导出。ArcFace 与 SFace 仍使用各自模型索引；旧格式可加载，旧 index/labels 在读取期间发生变化时会重新读取。

正式提交依次发布本 session 的样本、候选索引和 db 完成状态。db 的 session/generation 检查限制未完成候选的可见性；常规 train 和其他人的删除不会提前纳入 staging。`session.json` journal 和原索引备份支持中断恢复：

- 未提交的采样中断：owner 恢复时清除对应 staging。
- 候选索引已替换、db 尚未完成：恢复原索引，只清除本 session 的发布文件。
- db 已完成提交：恢复时保留已提交样本，清理遗留 staging；迟到取消也保留已完成登记。
- 回滚自身失败：保留 journal 和备份，候选身份保持不可见，报告待清理状态，由后续 owner 恢复继续处理。

旧版曾直接写进 `train_faces`、仍标为 registering 的未提交样本会保留到 `.registration_quarantine`，用于人工检查；启动训练与后续注册重试不再自动使用这批资料。

### 删除提交

删除的提交点是原子保存 `db.json` 中的身份撤销及 `deleted_people` tombstone。识别加载器把 db 纳入版本检查，并按仍有效的人员过滤索引，因此提交撤销后，即使旧索引文件暂时残留，该人员也不会继续被识别。

随后从已有 embedding/centroid 中过滤已撤销人员并清理样本、预览；删除不依赖剩余人员重新提取特征。显式 `train_face` 仍在主线程运行，删除过滤与文件清理也由主线程执行。

如果后半清理失败，查询可能得到 `state=failed, deleted=true, cleanup_pending=true, registered=false`：身份撤销已提交，余下清理尚未完成。用同一 face_id 再次 POST delete 会继续清理；audit 不会把 tombstone 对应的残留样本目录重新登记。撤销提交之前发生错误则不承诺 `deleted=true`，应读取实际字段与错误。

### 状态库与查询边界

- 图库 `db.json` 保存人员绑定、登记/session/generation 信息及删除 tombstone；正式识别还依赖对应模型索引。
- `runtime_state/face_management.sqlite3` 保存稳定编号、注册/删除/取消各自最新状态与内部轮次。
- API 构造时把旧 queued/started/progress 标为 failed/runtime_restarted。图库 journal 的恢复与 API 操作结果记录是两个层面，不能把该错误一概理解为所有资料已回滚。
- 旧库首次绑定可带姓名与编号；已有有效登记可由引擎返回 `already_registered`，无需重新采样。

注册、删除、取消的 management 事件仍通过 `record_events` 写本机状态库，供各自 HTTP 接口查询。默认 Unified 没有把这些结果通过可靠 outbox 发回房间。

### 规模与运维限制（2026-10-15补充）

- **每次注册都是全量重训**：采样完成后，`BackgroundFaceIndex`把整个样本目录复制到临时快照，新建一个后端实例，对**所有人员的所有样本**重新提特征（`face_index_worker.py:53` → `FaceLibrary.train`）。耗时随图库规模线性增长，并计入120秒总期限，所以人数较多时注册可能以`registration_timeout`失败。改进见[架构审计](架构审计与优化方案.md)P0-6。
- **没有列出图库人员的接口**：`GET /api/face/register`等列表返回的是本API记录的操作状态，最多`max_status_entries=100`条，不等于图库内容。
- **旧批处理工具**：`face_runtime/register.bat`调用旧独立入口，从旧JPEG房间`ws://192.168.1.19:8090/robot/room/reb_vision`取帧，默认LiveKit部署没有该房间的发布者，因此不可用于现场注册，应使用本HTTP接口。`train.bat`、`delete_face.bat`可以离线运行，但与正在运行的Unified同时写`db.json`和索引时没有进程间锁。Unified会在每个Face周期检测索引文件替换并热加载。

## 7. 只读视觉任务与实体查询

`GET /api/vision/state` 由构造器的 `vision_state_provider` 提供，只读且受同一 Bearer 鉴权保护。默认 Unified 接入 `RuntimeStatus.snapshot`；未接 provider 时返回 404 `vision_state_unavailable`。

```powershell
Invoke-RestMethod -Uri "$visionBase/api/vision/state" -Headers $visionHeaders
```

响应包含 `runtime_session_id`、查询时间、`interaction`、有界 `commands` 结果列表，以及当前实体 `entities` 和 `entities_fresh`。视觉任务结果可反映 queued、accepted、rejected、searching、found、ambiguous、unavailable 及 completed/cancelled/failed 等状态；具体原因查看 `reason`。过期的观测结果会在查询中标为 searching/observation_stale，过期实体不继续列出。

单版最终Face目标采用最大有效可见整数框，不受点名、对话、质量评分、移动、巡视或稳定等待覆盖；Face停止、全局停止仍有效；Object/Gesture任务不使Face让位。视觉状态在最终选脸与表情处理后投影，与紫框及Face输出使用同一张脸。普通追踪found只说明目标可见；identify_face中姓名尚未确认仍为searching/identity_unconfirmed，不能把检测到框当作认出了身份。speaker/pointing引用脸与最终最大脸不同时返回ambiguous/largest_face_reference_mismatch；current引用则按最终最大脸已经确认的name判断。

当前Face房间轨迹包含area_ratio，按实际输出整数bbox占完整源图面积计算，0～1数值、六位小数精度。这个字段不增加到Object或Gesture，也不改变人脸管理HTTP请求/结果结构；具体消息示例见[README](../README.md)。

实体/轨迹 ID 属于当前运行会话和新鲜观测，调用方应同时检查 `runtime_session_id` 与 `entities_fresh`。该接口提供外部关联视觉任务与实体 ID 的查询渠道，不等同于自动判定谁在说话，也不构成机器人执行 ACK。人脸注册、删除、取消有独立稳定编号和状态，仍查询各自 `/api/face/...` 路径，管理操作不会混入这里的视觉 commands 列表。

最大脸只决定本地关注，不重新绑定任务actor；entities仍返回全部新鲜关联。注册已经锁定的track_id也保持独立：画面出现更大的人脸不会把正在进行的采样自动切给另一人。

## 8. 实现与验证依据

当前实现入口：[API](../unified_runtime/face_registration_api.py)、[状态库](../unified_runtime/face_operation_store.py)、[FaceEngine](../unified_runtime/face_engine.py)、[后台索引](../unified_runtime/face_index_worker.py)、[人脸库](../face_runtime/face_library.py)、[主循环](../unified_runtime/main.py)、[视觉状态投影](../unified_runtime/runtime_status.py)。

2026-10-09离线回归556项通过，其中覆盖HTTP、临时图库、身份/操作状态与提交边界；完整范围见[核对记录](代码与文档核对记录.md)及[本次JSON](audit/2026-10-09-offline-tests.json)。[09-07测试结果](audit/2026-09-07-bugfix-tests.json)仅保留当时受控进程中断等验证。

本轮源码与离线测试不等于 Windows 设备部署、真实人脸模型识别精度、外部房间投递或机器人执行验证。journal 处理的是已覆盖的进程中断与文件操作失败；不能据此宣称硬件断电下所有文件拥有完整事务。新 NPZ 具有单文件提交边界，外部未升级工具分两次写旧 index/labels 的行为仍受其自身提交方式限制。
