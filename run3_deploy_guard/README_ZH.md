# Run3 站立接管保护（仅 MuJoCo 仿真）

## 这是什么，不是什么

这是**拒绝危险/未验证的接管请求**的临时保护，不是新的策略或起跑修复。
R1+X 请求 run3 策略时，当前版本一律拒绝，不停止已有 stand 控制器。
零速、低速、3m/s 都没有获得落地接管放行资格。没有隐藏的启用开关。
L1+Y 站立、L1+A 阻尼等原入口保留。只能连接 127.0.0.1。
它不会自动启动 stand：操作前必须已经在运行 stand。

此代码只保护本入口的摇杆回调，**不是 SDK HTTP/CLI 全局拦截器**。
不要另行调用 SDK 的 walk/start 或 switch 来绕开此保护。
不要据此在实机试验，不要把无跌倒误报为 run3 具备了站立能力。

## 已完成验证

- 原始新策略的零速落地接管：两次约1.80秒跌倒；原装策略同链路8秒通过。
- 保护版：实际官方 main.py/SDK/MuJoCo 链路，真实 SensorJoy R1+X 请求。
- 4组、每组20秒：请求0m/s两次、1m/s一次、3m/s一次，全部保持站立。
- 四组请求后和结束时均从能力服务读回 stand=true、walk=false；日志均有 RUN3_SWITCH_BLOCKED。
- 没有执行跑步策略推理，没有改权重、增益或动作限幅；无训练、无新增Flux GPU任务。
- 8项单元测试通过；这些是标称CPU仿真，不是随机鲁棒性或硬件认证。
- 仿真初始化站立时支撑基座，落地自由稳定1秒后开始计时；之后不再施加基座支撑。

## 安装（保留原 main.py，不覆盖）

将本目录中的 `main_run3_guarded.py` 和 `run3_switch_gate.py` 复制到你本地
`humanoid-rl-deploy-python/` 根目录，和原 `main.py`、`controllers/` 放在一起。
原来的 ONNX/YAML 无需再次下载或改动。若同名文件已存在，先自行备份再决定是否替换。

继续使用此前能运行 MuJoCo 和 SDK 的 Python 环境，三个终端分别启动：

```bash
# 终端1：你的 simulator.py 所在目录
export ROBOT_TYPE=HU_D04_01
python3 simulator.py
```

```bash
# 终端2：humanoid-rl-deploy-python 根目录
export ROBOT_TYPE=HU_D04_01
python3 main_run3_guarded.py 127.0.0.1
```

第三个终端启动你原来的 robot-joystick。先用 L1+Y 站立，再按 R1+X。
预期是打印 `RUN3_SWITCH_BLOCKED ... current ability unchanged` 并继续站立，
**不会进入跑步**。请勿同时运行原 main.py，否则原进程仍可能响应同一个按钮并启动策略。

## 后续尚未解决

还需要真正验证从站立到跑步、停止/低速、恢复站立等能力。
不可用“把 max_vx 改成3”替代：当前官方代码只是直接 clip 摇杆输入，而非速度倍率；
此前直接给3m/s的落地接管也出现失败。任何额外GPU训练都需另行明确预算。