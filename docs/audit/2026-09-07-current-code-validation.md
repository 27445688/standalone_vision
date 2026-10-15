# 2026-09-07 当前源码核对：验证记录

> **历史记录（2026-10-09标记）**：本文保留原审计/修复/字段设计及当时验证；正文中的“当前”“本轮”、测试数量、输入链路和相邻版本结论仅适用于原记录日期。最新实现见[架构说明](../统一单摄像头架构.md)，本次验证见[核对记录](../代码与文档核对记录.md)。

> 修复前快照：本文保留本轮实施前的源码问题、行号和验证证据。用户授权修复后，当前实现与最终验证统一见[本轮缺陷修复与架构收敛](../本轮缺陷修复与架构收敛.md)；下文“未修复”指当时状态。

本轮审计对象为standalone_vision源码快照。本机为macOS、Python 3.11.9；没有Git元数据。本轮更新文档与审计证据，未修业务实现、部署配置或模型，没有接入生产房间、打开真实摄像头、操作机器人或生产人脸库。

## 1. 现有测试集合

本轮实际执行（项目根目录）：

```bash
python3 scripts/run_offline_tests.py --report docs/audit/2026-09-07-current-code-tests.json
```

- 运行389项，0项failure、10项error，其余379项无失败/错误；运行结果不是全通过。
- 十项错误的根因均是ModuleNotFoundError: No module named 'websockets'。涉及CoordinatePublisher异步发送测试和FFmpeg原生/回退两项测试，不归因成业务断言失败。
- 脚本默认排除1项真实表情ONNX模型前向；本轮没有使用--models，也没有运行--check-models。
- 测试计时15.039秒是runner执行测试部分，不包含前面的发现/导入耗时。

[完整结果JSON](2026-09-07-current-code-tests.json)与[原始日志](2026-09-07-current-code-tests.log)保留当前输出。历史报告中的362/340/389项通过属于各自运行，不覆盖本轮结果。

**测试环境副作用：** 测试发现/导入Ultralytics时，它检测到缺lap并自动安装lap 0.5.13。发现后已卸载此次安装，核对lap恢复缺失。没有为凑齐测试结果安装websockets或改动其他依赖。后续定向复现设置YOLO_AUTOINSTALL=false；离线runner目前只排除了一个模型前向，没有普遍隔离第三方import的自动安装行为。

以后在受控环境运行可先关闭该行为，Windows CMD示例：

```bat
set "YOLO_AUTOINSTALL=false"
.venv\Scripts\python.exe -B scripts\run_offline_tests.py --report docs\audit\next-offline-tests.json
```

缺少对应依赖仍可能导致import失败；需要使用已准备好的匹配环境，不能把关闭自动安装当成依赖已齐备。

## 2. 环境元数据

本轮执行：

```bash
python3 scripts/check_runtime_environment.py --warn-only --snapshot docs/audit/2026-09-07-current-code-environment.json
```

[环境JSON](2026-09-07-current-code-environment.json)记录与Windows constraints的8项不匹配，包括本机缺websockets、onnxruntime-gpu，以及NumPy/OpenCV/Pillow/Ultralytics/MediaPipe版本不同。这是全constraints对照，不是按SFace/camera等安装profile的验收，也不是CUDA/模型/外部FFmpeg可用性检查。

## 3. 十个定向业务场景

主代理读取复现脚本后独立执行归档版本：

```bash
YOLO_AUTOINSTALL=false PYTHONDONTWRITEBYTECODE=1 python3 docs/audit/reproduce_current_perception.py
YOLO_AUTOINSTALL=false PYTHONDONTWRITEBYTECODE=1 python3 docs/audit/reproduce_current_transport.py
PYTHONDONTWRITEBYTECODE=1 python3 docs/audit/reproduce_current_interaction.py
```

| 脚本与输出 | 场景数 | 范围 |
| --- | --- | --- |
| [感知脚本](reproduce_current_perception.py) / [结果](2026-09-07-current-perception-reproductions.json) | 3 | 真实ObjectEngine/TargetSelector/Fusion/Context＋内存检测器；不构造模型 |
| [通信与图库脚本](reproduce_current_transport.py) / [结果](2026-09-07-current-transport-reproductions.json) | 6 | 临时图库＋伪embedding＋内存SQLite/队列；不启动HTTP或网络 |
| [交互脚本](reproduce_current_interaction.py) / [结果](2026-09-07-current-interaction-reproduction.json) | 1 | 真实InteractionContext，受控命令和时间 |

十项均通过“当前问题存在”的断言。其中C09验证时钟重置行为，是否改变它需要明确接入时间契约；其余为已确认缺陷/业务流程缺口。脚本不是修复后的通过测试，后续修复时应将断言改成正确业务结果，不能维持当前错误行为来追求绿色。

相关原因、源码行号和验收见[当前代码审计与优化建议](../当前代码审计与优化建议.md)。默认主入口适用性由实际调用链核对，脚本没有构造完整生产模型与房间链路。

## 4. 文档与源码一致性

[核对基线](2026-09-07-current-code-baseline.json)保存133个源码/配置/文本文件指纹，其中包含本轮更新的订阅信息.txt。最终复查其余132个源码/配置文件均未变化，并解析Python语法、JSON和文档本地链接；机器检查结果见[文档检查JSON](2026-09-07-current-doc-checks.json)。

当前README、架构、注意力、HTTP和预览说明已去除“旧正文＋新补丁优先”的阅读方式；历史审计/修复报告保留原结果并标明历史身份。HTTP示例、视频/输出v2独立开关、健康检查、后台注册和同步删除重训已交叉核对源码。

## 5. 仍未覆盖

未在Windows执行BAT/监督器，未操作浏览器连接，不证明FFmpeg/摄像头型号兼容性或外部房间v2转发；未运行真实多人/多手采集、遮挡交叉、真人识脸/识物/表情精度或机器人动作；未测现场GPU、持续运行或端到端延迟。源码确定的参数漂移和回调竞态与实际现场复现应分开报告。
