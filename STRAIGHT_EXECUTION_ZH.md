# 已批准的完整直线跟踪对照执行说明

本文件更新 `STRAIGHT_TRIAL_ZH.md` 中的准备状态，不代表策略已经改善。

- 用户在2026-12-03批准完整配对对照，随后明确指定改用当前已授权的 `flux`，不再等待 `flux1203`。
- 最多4个GPU任务：原配置续训、收紧角速度奖励续训、两份新checkpoint各一次独立评估。串行、单张4090D24GB、每任务worker上限900秒，累计worker上限3600秒；不自动重试。worker上限不覆盖平台排队、拉取、启动和释放，不是账单金额封顶。
- 两份训练均独立从 TASK_20261203_114/model4487872、SHA256 `7980657b7aa9808c639ee1847dd4cf5b7249dd933bfd8da4ce7ba6b2032fb7d7` 恢复原生模型和优化器、课程与全局熵日程。每份目标300更新、2048环境、seed42、训练软限600秒、worker硬限900秒。未完成300更新时不作等更新数对照结论，也不自动加时。
- 仅候选将角速度跟踪奖励std从0.5变为0.2。共同加入worker守护计时器，以及日志/checkpoint中的profile溯源；这些不改变奖励或动作。基线仍是原奖励原配置。
- 先启动基线，核验完成、输出checkpoint和SHA、实际更新数之后再启动候选；任何集成或回传失败即停下，不追加计费重试。
- 随后的独立评估必须绑定实际新模型SHA和iter，旧 `run3_eval_bundle` 仍绑定旧模型，禁止直接把它的结果当作新候选评估。
- 已有一次GPU训练与一次GPU评估链路可用，但本修订的profile/checkpoint元信息和worker守护器仅经过CPU检查，尚未经过新的IsaacLab/PPO原生验证。
- 训练使用TensorBoard；W&B记录由ARIA作为外部任务调度及结果证据快照维护。快照显示finished不代表远程训练已结束；以 `remote_training_complete`、Flux任务状态和已验证checkpoint为准。
- 既有训练分支及原dirty checkout均保持不变，本修订发布到独立新分支。不会向worker传递个人Flux/GitHub/W&B凭据。