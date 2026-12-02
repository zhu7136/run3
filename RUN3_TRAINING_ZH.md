# Oli 3 m/s 仿真跑步实验

## 第二轮：从已验证 checkpoint 续训一小时

- 第一轮实际完成 791 次更新，仍在 0.3–1.0 m/s 课程；没有达到 3 m/s 验收标准。
- 第二轮复用相同镜像与其自带 RSL 实现，不切换整个算法库。父任务 checkpoint 由平台挂载到 `run3/resume_input/`，启动前必须匹配 SHA-256。原生加载后逐张量核对 policy 与 optimizer，恢复累计迭代、采样数及课程。仿真物理状态和 RNG 不恢复，不是逐位连续轨迹。
- 用显式全局更新日程替代依赖镜像实现的隐式熵衰减：`max(0.001, 0.01 * 0.8 ** (completed_updates // 500))`。恢复第 791 次后，下一次更新系数应为 0.008；第 1000 次后应为 0.0064。不会直接重置或裁剪已学习的动作噪声参数。
- 本轮训练软限 3600 秒，worker 上限 3900 秒，每 50 次更新保存；只提交一次，不自动重试。worker 上限不含平台排队、克隆、容器启动及资源释放，不是账单封顶。
- 独立确定性评测尚未执行，第二轮训练也不能代替固定速度评测。

## 状态与边界

- 本分支是实验代码，不是已训练模型，也没有证明机器人已能以 3 m/s 跑步。
- 上游基线：`limxdynamics/humanoid-rl-isaaclab@6c57cf925463c0aad88e815c298e37e0cb03260f`。
- 发布形式为代码快照，保留上游许可证与归属；不附带上游 `.github` 自动工作流，也未请求扩大 Token 权限。完整上游历史仍可从原仓库核查。
- 机器人描述固定到 Git 子模块 commit `cfbacf6a8bf0e52f7fac98dcd34eedac0b9e9d30`。
- 目标环境：Python 3.10 / Isaac Sim 4.5 / Isaac Lab 2.0.0 / PyTorch 2.5.1。
- 原始 `LimX-Oli-31dof-Velocity` 配置不变；新增实验任务 `LimX-Oli-31dof-Run3`。
- 本分支准备时通过了 9 项新增 CPU 测试、5 项上游任务配置静态检查和 Python 编译检查；尚未经过 Isaac Sim 运行验证。
- 不含 Flux / GitHub / W&B 密钥；训练默认输出 TensorBoard，不假装已接通实时 W&B 曲线。

## 实验设计

只训练机体前向移动，横向和偏航速度指令固定为零，保留原始 500 Hz 物理仿真、100 Hz 策略频率、31 关节动作与 510 维历史观测接口、执行器限制和训练随机化。

速度课程依次使用：`[0.3,1.0] → [0.8,1.5] → [1.3,2.0] → [1.8,2.5] → [2.3,3.0] m/s`。

升级条件不是固定训练时长：每阶段先跳过 2000 个控制步的过渡窗口，至少经过 10000 个控制步并累计 4096 个完成回合，85% 回合必须存活满 20 秒、没有非超时终止、时间积分 xy 跟踪奖励达到满分的 80%。失败不升级，达到最高阶段后不再提高速度。该指标只是课程门槛，不是最终 3 m/s 验收。

步态假设：周期由 1.2 秒改为 0.6 秒，支撑阈值由 0.55 改为 0.45，允许奖励参考中出现腾空。这个改动可能使低速学习更难；需要与原始步态做对照，不保证最优。没有放宽力矩、关节或姿态终止限制。

## 获取与本地检查

```bash
git clone --recurse-submodules --branch aria/oli-run3-20261202 https://github.com/zhu7136/run3.git
cd run3
python -m unittest discover -s tests -p test_run3.py -v
python -m compileall -q scripts source run3_tools flux
```

`humanoid-description` 子模块必须完整可读；单个顶层 USD 存在不等于其引用资产全部有效。完整资产解析属于仿真 smoke 的验收内容。

## Flux 入口：单次有界 smoke

在与上述版本匹配且包含依赖的镜像中：

```bash
gm-run run3/flux/bootstrap.py --mode smoke --hard_seconds 1800 --soft_seconds 1200
```

预设为 128 个并行环境、5 次完整 PPO 更新、seed 42。它只验证运行链路，不评价跑步性能。bootstrap 不会自动安装依赖或回退到外网下载；缺包即失败，修复后是否再启动须按当前执行预算决定。

`soft_seconds` 从 runner 创建后开始，在一次完整 PPO 更新后检查停止并保存，不能保证卡死的 GPU 调用会及时返回。bootstrap 的父进程在 worker 时间上限前发送终止信号，必要时终止训练进程组；预留退出与检查时间。此计时**不覆盖平台排队、仓库拉取、容器启动或资源释放**，也不是平台账单封顶。

启动计费任务前须明确 GPU、次数、时限与实际计费单位。本文件不构成启动授权，也不提供未经验证的 Flux 自动停机参数。

## 训练与断点

完成相同组合的 smoke 后，可使用 `--mode train`，预设为 2048 环境、至多 10000 更新，仍受相同软/硬时限约束。30 分钟 worker 上限不意味着能达到 3 m/s。

```bash
gm-run run3/flux/bootstrap.py --mode train --hard_seconds 1800 --soft_seconds 1200
```

检查点目录：`logs/rsl_rl/run3_smoke/` 或 `logs/rsl_rl/run3_train/`。包含周期模型、`model_final.pt`、环境/算法配置、TensorBoard events 和 `run3_completion.json`。`outputs/run3_<mode>/completion.json` 记录最终文件哈希、大小、实际更新数和课程状态。

bootstrap 验证 checkpoint 非空、参数有限、优化器和课程元信息存在。但这**不等于**已验证平台上传、下载或同框架重新加载；必须用 Flux 的实际模型列表和文件下载结果另行确认。`remote_persistence_verified` 在这些验证前一直为 false。

原生 `train.py --resume --load_run ... --checkpoint ...` 可恢复本分支 checkpoint 的模型、优化器、迭代号、课程及熵系数。仿真环境和随机数状态不恢复，熵衰减的间隔相位沿用上游的 invocation-relative 逻辑，因此不宣称逐位等价的无缝续训。bootstrap 当前只包装新训，不会把一个未经核验的旧 checkpoint 自动当成恢复训练。

## 3 m/s 独立评估

仅使用可信来源、已验哈希的本分支 checkpoint：

```bash
python scripts/rsl_rl/evaluate_run3.py --headless \
  --checkpoint /path/to/model_final.pt --sha256 VERIFIED_SHA256 \
  --num_envs 100 --seed 2026 --output outputs/eval_run3.json
```

评估每个环境的第一个 20 秒回合，指令恒定为前向 3 m/s、横向及转向为零，排除前 2 秒加速期，保留继承的 reset 随机化，关闭周期推搡。超时算存活，其他终止算失败。自动 reset 后的后续回合不重复纳入。

逐回合报告实际机体前向平均速度、MAE、存活、足端同时离地比例；跟踪通过要求存活、平均速度在 3±0.2 m/s、MAE≤0.3 m/s。没有加速期后采样的早期失败仍计入失败总数，并显式报告其数量。不会只报告存活样本的漂亮指标。

`--video` 可记录视频，依赖镜像中的相机与编码组件。腾空比例本身不足以证明合理跑姿；需要查看视频、接触和滑移，之后再做独立 MuJoCo sim2sim 验证。该代码不控制实体机器人。

## 尚需实测

1. Flux worker 的实际 Python 解释器、完整依赖和 USD 引用解析。
2. 新任务的 Isaac Lab 配置实例化、PPO 更新及课程运行。
3. 平台 checkpoint 扫描/上传、文件取回、哈希和重新加载。
4. 4090D 上的实际吞吐、显存使用、账单单位以及达到目标所需训练预算。
5. 固定 3 m/s 的独立测试、视频和跑步/滑移判断。