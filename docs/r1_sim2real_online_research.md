# Unitree R1 Sim2Real 部署资料汇总与实现准备

## 1. 文档目的

本文汇总截至 2026-07-17 对 Unitree 官方仓库、ASAP 当前 R1 训练配置和
现有 `sim2real` 控制链的核对结果，为后续实现 Unitree R1 EDU（无灵巧手、完整
26 DoF）真机部署代码提供可验证的接口约定。

本文只覆盖资料核对和实现设计，不表示当前策略已经满足真机安全部署条件，也不包含
真机控制代码、模型 checkpoint、ONNX、运动数据或其他大型实验产物。

目标控制链为：

```text
R1 LowState
  -> DDS 电机索引到 ASAP 策略关节顺序的映射
  -> 425 维 actor observation
  -> R1 26-DoF ONNX 策略
  -> 26 维 position action
  -> ASAP 策略关节顺序到 DDS 电机索引的映射
  -> R1 LowCmd
```

## 2. 检索范围与官方版本

本次优先使用 Unitree 官方 GitHub 仓库，并将关键结论固定到明确 commit：

| 来源 | Commit | 用途 |
|---|---|---|
| `unitreerobotics/unitree_sdk2` | `21d0a3b2c46ee48c8fdf2783becb6be3beb0a59b` | R1 低层控制流程、DDS 索引、控制频率、CRC、运动服务释放 |
| `unitreerobotics/unitree_sdk2_python` | `e4cd91f051aaa77a70600e3d2bf7f50889db1980` | Python HG IDL、35 槽消息、CRC、DDS、周期线程和 MotionSwitcher |
| `unitreerobotics/unitree_rl_mjlab` | `1425b15f73bd4095f0df53709d7c389c3eb9e790` | R1 24-DoF 官方策略部署结构、PD、action scale 和 FSM |
| `unitreerobotics/unitree_mujoco` | `ae6a8403e272733e9996ef59990880330496177f` | 官方 R1 MuJoCo scene 和机器人资产 |

Unitree 支持网站对自动请求返回安全拦截，因此本文中的程序接口结论以 Unitree 官方
GitHub 源码为准。实际连接机器人前，仍需由操作者通过可交互浏览器核对对应 R1 固件版本的
官方开发说明和安全要求。

## 3. 当前 ASAP R1 接口状态

仓库已经具备以下 R1 训练侧资产：

- `humanoidverse/config/robot/r1/r1.yaml`
  - 完整 26-DoF 策略关节顺序；
  - 位置、速度、力矩限制；
  - 默认姿态；
  - PD 增益；
  - `action_scale: 0.25`。
- `humanoidverse/config/exp/r1_26dof_motion_tracking.yaml`
  - R1 phase-based motion-tracking 训练组合。
- `humanoidverse/data/robots/r1/R1.urdf`
  - 完整 26-DoF R1 URDF。
- `humanoidverse/data/robots/r1/r1_fitmotionONLY.xml`
  - R1 动作重定向模型。

已经完成的验证包括 26 维训练接口、425 维 actor observation 和 PPO 单轮 smoke test。
这些工作尚未实现以下内容：

- R1 DDS joint mapping；
- R1 专用 `sim2real` 配置；
- R1 26-DoF 策略部署入口；
- R1 LowState CRC、通信超时和电机错误检查；
- R1 Passive/FixStand/Policy/Fault 状态机；
- R1 Sim2Sim 闭环；
- 吊装或落地真机验证。

当前仓库中也没有可用于本任务的 R1 ONNX 策略。现有 `sim2real/models` 均为 G1 模型。

## 4. R1 DDS 消息和电机槽位

### 4.1 DDS 消息类型

R1 使用 Unitree HG 消息：

```python
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
```

话题为：

```text
rt/lowstate
rt/lowcmd
rt/secondary_imu  # 可选 torso IMU
```

Python SDK 的 HG 默认消息包含：

```text
LowCmd.motor_cmd:     35 slots
LowState.motor_state: 35 slots
```

因此必须区分：

```text
策略关节数量：          26
受控电机数量：          26
DDS motor 数组容量：    35
```

不能使用一个含义模糊的 `NUM_MOTORS` 同时表示以上三个概念。

### 4.2 官方 R1 DDS 电机索引

官方 R1 `JointIndex` 为：

```text
0..5    左腿
6..11   右腿
12..13  waist roll/yaw
15..19  左臂
22..26  右臂
29..30  head pitch/yaw
```

官方低层示例的受控槽位顺序为：

```python
R1_CONTROLLED_DDS_INDICES = [
    0, 1, 2, 3, 4, 5,
    6, 7, 8, 9, 10, 11,
    12, 13,
    15, 16, 17, 18, 19,
    22, 23, 24, 25, 26,
    29, 30,
]
```

未使用槽位包括：

```text
14, 20, 21, 27, 28, 31, 32, 33, 34
```

这些槽位不应被 R1 26-DoF 策略写入；初始化时应保持禁用状态。

## 5. ASAP 策略关节到 DDS 的映射

ASAP 当前 R1 策略顺序与官方 DDS 顺序不同。ASAP 将 head pitch/yaw 放在腰部之后、
双臂之前，而官方 DDS 将头部放在索引 29/30。

完整映射如下：

| 策略索引 | 关节名称 | DDS 索引 |
|---:|---|---:|
| 0 | `left_hip_pitch_joint` | 0 |
| 1 | `left_hip_roll_joint` | 1 |
| 2 | `left_hip_yaw_joint` | 2 |
| 3 | `left_knee_joint` | 3 |
| 4 | `left_ankle_pitch_joint` | 4 |
| 5 | `left_ankle_roll_joint` | 5 |
| 6 | `right_hip_pitch_joint` | 6 |
| 7 | `right_hip_roll_joint` | 7 |
| 8 | `right_hip_yaw_joint` | 8 |
| 9 | `right_knee_joint` | 9 |
| 10 | `right_ankle_pitch_joint` | 10 |
| 11 | `right_ankle_roll_joint` | 11 |
| 12 | `waist_roll_joint` | 12 |
| 13 | `waist_yaw_joint` | 13 |
| 14 | `head_pitch_joint` | 29 |
| 15 | `head_yaw_joint` | 30 |
| 16 | `left_shoulder_pitch_joint` | 15 |
| 17 | `left_shoulder_roll_joint` | 16 |
| 18 | `left_shoulder_yaw_joint` | 17 |
| 19 | `left_elbow_joint` | 18 |
| 20 | `left_wrist_roll_joint` | 19 |
| 21 | `right_shoulder_pitch_joint` | 22 |
| 22 | `right_shoulder_roll_joint` | 23 |
| 23 | `right_shoulder_yaw_joint` | 24 |
| 24 | `right_elbow_joint` | 25 |
| 25 | `right_wrist_roll_joint` | 26 |

部署配置应保存：

```python
POLICY_TO_DDS = [
    0, 1, 2, 3, 4, 5,
    6, 7, 8, 9, 10, 11,
    12, 13,
    29, 30,
    15, 16, 17, 18, 19,
    22, 23, 24, 25, 26,
]
```

启动时至少验证：

```python
assert len(POLICY_TO_DDS) == 26
assert len(set(POLICY_TO_DDS)) == 26
assert min(POLICY_TO_DDS) >= 0
assert max(POLICY_TO_DDS) < 35
assert POLICY_TO_DDS[14:16] == [29, 30]
```

读取和发送必须使用同一映射：

```python
policy_q[joint_index] = low_state.motor_state[
    POLICY_TO_DDS[joint_index]
].q

low_cmd.motor_cmd[
    POLICY_TO_DDS[joint_index]
].q = policy_target_q[joint_index]
```

## 6. R1 控制模式和 CRC

### 6.1 mode_machine

当前 G1 配置中的 `MODE_MACHINE: 5` 不能直接用于 R1。

官方 R1 低层示例采用以下流程：

1. 等待第一条 CRC 正确的 `LowState`；
2. 从 `LowState.mode_machine` 获取当前机器人类型；
3. 将该值复制到后续 `LowCmd.mode_machine`；
4. 当 `mode_machine` 变化时记录日志或进入安全状态。

官方 MJLab R1 控制器还会检查机器人类型是否匹配。Python 实现应至少同步并验证
`mode_machine`，不能使用 G1 的硬编码值。

### 6.2 电机 mode

官方 R1 low-level 示例对受控槽位使用：

```python
low_cmd.motor_cmd[dds_index].mode = 1  # Enable
```

当前 ASAP G1 `CommandSender` 对部分电机使用 `0x0A`，该逻辑不能直接复用于 R1。

### 6.3 PR/AB 模式

官方定义：

```text
mode_pr = 0: PR，ankle pitch/roll 关节坐标
mode_pr = 1: AB，并联机构 A/B 坐标
```

当前 ASAP R1 策略在仿真中输出 ankle pitch/roll 目标，因此部署必须保持：

```python
mode_pr = 0
```

如果错误地使用 AB 模式，策略第 4/5 和 10/11 维的语义会改变。

### 6.4 CRC

Python SDK 当前版本已经支持 HG `LowCmd` 和 `LowState` CRC：

```python
crc = CRC()

if low_state.crc != crc.Crc(low_state):
    # 丢弃状态，不更新控制目标
    ...

low_cmd.crc = crc.Crc(low_cmd)
```

当前 ASAP `StateProcessor` 没有校验 LowState CRC，R1 实现应补齐。

## 7. 控制频率与线程结构

### 7.1 训练频率

当前 R1 训练配置使用：

```text
Isaac Gym physics:     200 Hz
physics dt:            0.005 s
control decimation:    4
policy/control dt:     0.02 s
policy rate:           50 Hz
```

### 7.2 官方低层发送频率

官方 R1 low-level 示例使用两个 2 ms 周期线程：

```text
LowCommandWriter: 500 Hz
Control:          500 Hz
```

Python SDK 的 `RecurrentThread` 基于 Linux `timerfd`，可用于周期写命令。

### 7.3 推荐结构

ASAP R1 建议采用双频架构：

```text
LowState DDS callback
  - 校验 CRC
  - 更新时间戳
  - 更新 q/dq/IMU/mode_machine/error

50 Hz policy thread
  - 构造 425 维 observation
  - ONNX inference
  - 安全裁剪
  - 更新共享 26 维 q_target

500 Hz command writer
  - 读取最新 q_target
  - 写 26 个受控 DDS 槽位
  - 保持 mode_pr/mode_machine
  - 计算 LowCmd CRC
  - 发布 rt/lowcmd
```

当前 ASAP `CommandSender` 只在每次策略推理后写一次命令，约为 50 Hz。R1 实现不应
直接延续该结构。

共享状态需要锁或原子快照，避免 writer 读取到只更新了一部分的 action/target。

## 8. 425 维 observation 精确合约

### 8.1 最终拼接顺序

配置文件中显示的 YAML 列表顺序不是最终 ONNX 输入顺序。
`LeggedRobotBase._post_config_observation_callback()` 会执行：

```python
obs_keys = sorted(obs_config)
```

因此当前 R1 actor observation 的实际顺序是：

| 字段 | 维度 | 范围 |
|---|---:|---:|
| `actions` | 26 | `[0:26]` |
| `base_ang_vel` | 3 | `[26:29]` |
| `dof_pos` | 26 | `[29:55]` |
| `dof_vel` | 26 | `[55:81]` |
| `history_actor` | 340 | `[81:421]` |
| `projected_gravity` | 3 | `[421:424]` |
| `ref_motion_phase` | 1 | `[424:425]` |

合计：

```text
26 + 3 + 26 + 26 + 340 + 3 + 1 = 425
```

这里的 `actions` 是上一控制周期经过训练环境 action clip 后的原始策略 action，不是
乘 `0.25` 后的 position offset，也不是加上默认角度后的电机目标。

### 8.2 字段计算

```python
actions = previous_raw_policy_action
base_ang_vel = pelvis_imu_gyroscope * 0.25
dof_pos = measured_q_in_policy_order - default_q
dof_vel = measured_dq_in_policy_order * 0.05
projected_gravity = inverse_rotate(base_quaternion, [0.0, 0.0, -1.0])
ref_motion_phase = motion_time / motion_length
```

部署时不应加入训练 observation noise，但必须保留训练中的 scale。

### 8.3 history_actor 内部顺序

`history_actor` 也按照 key 字母顺序拼接：

| 历史字段 | 每帧维度 | 帧数 | 合计维度 |
|---|---:|---:|---:|
| `actions` | 26 | 4 | 104 |
| `base_ang_vel` | 3 | 4 | 12 |
| `dof_pos` | 26 | 4 | 104 |
| `dof_vel` | 26 | 4 | 104 |
| `projected_gravity` | 3 | 4 | 12 |
| `ref_motion_phase` | 1 | 4 | 4 |

合计：

```text
104 + 12 + 104 + 104 + 12 + 4 = 340
```

单个字段内部的时序为：

```text
history[:, 0] = 最近的历史帧
history[:, 1] = 更早一帧
history[:, 2] = 再早一帧
history[:, 3] = 最早一帧
```

训练环境在构造当前 observation 后才将当前帧加入 history。因此第 `t` 次推理输入为：

```text
current: t
history: t-1, t-2, t-3, t-4
```

reset 后 history 为全零，不能默认用当前状态填满四帧。

### 8.4 四元数格式

Unitree LowState IMU 使用：

```text
w, x, y, z
```

Isaac Gym 内部使用：

```text
x, y, z, w
```

当前 `sim2real` NumPy helper 按 `wxyz` 处理，HumanoidVerse 训练 helper 按 `xyzw`
处理。实现时可以选择任一形式，但必须用单元测试验证两者对相同姿态产生完全一致的
`projected_gravity`。

### 8.5 phase

训练环境中的 phase 使用：

```python
motion_time = (episode_length + 1) * 0.02 + motion_start_time
phase = motion_time / motion_length
```

对于固定单动作部署，启用策略时应重置 `episode_length` 和 history，并从下一控制帧开始
推进 phase。首个策略 observation 通常对应 `0.02 / motion_length`，而不是严格的 0。

## 9. Action 和 PD 合约

训练侧为 position control：

```python
raw_action = clip(policy_output, -100.0, 100.0)
target_q = default_q + raw_action * 0.25
```

部署侧需要再执行：

- 所有数值 finite 检查；
- joint position hard limit；
- 每周期目标位置增量限制；
- 可选目标速度限制；
- watchdog 和姿态保护。

### 9.1 应使用的策略匹配增益

官方 SDK ankle swing 示例使用较大的演示增益，例如腿部 `200/3`、腰部 `300/5`。
这些值不等于 ASAP 当前训练增益。

ASAP R1 策略部署应优先匹配 `humanoidverse/config/robot/r1/r1.yaml`：

| 关节组 | Kp | Kd |
|---|---:|---:|
| hip/knee | 100 | 2.0 |
| ankle pitch/roll | 40 | 2.0 |
| waist roll/yaw | 100 | 2.0 |
| shoulder pitch/roll | 40 | 2.0 |
| shoulder yaw/elbow/wrist roll | 20 | 1.0 |
| head pitch | 50 | 2.0 |
| head yaw | 10 | 0.1 |

首次吊装验证可以额外施加全局 gain scale，但不能在没有记录的情况下改变不同关节组之间
的相对增益。

## 10. 运动服务释放和安全状态机

### 10.1 MotionSwitcher

官方 R1 low-level 示例在发布 `rt/lowcmd` 前执行：

```text
MotionSwitcherClient.Init
CheckMode
ReleaseMode
重复检查，直到没有高层运动服务占用机器人
```

实现必须检查每次 RPC 返回码，不能忽略 ReleaseMode 失败。

默认 dry-run 和只读状态模式不得调用 ReleaseMode。只有显式进入真机控制模式后，才能
释放现有运动服务并创建 LowCmd Publisher。

### 10.2 推荐状态机

```text
DISCONNECTED
    |
    | 收到新鲜、CRC 正确且映射完整的 LowState
    v
PASSIVE
    |
    | 操作者明确确认
    v
FIX_STAND
    |
    | 3 秒或配置时间内插值到 default_q
    v
POLICY
    |
    | 通信超时 / CRC 连续失败 / 电机错误 / 姿态异常 /
    | NaN/Inf / action 跳变 / 用户急停
    v
PASSIVE 或 FAULT
```

### 10.3 Passive 行为

官方 MJLab FSM 的 Passive 状态使用：

```text
kp = 0
kd > 0
dq = 0
tau = 0
q 跟随当前测量角度
```

这比当前 ASAP 中仅将 `use_policy_action=False` 更明确。R1 实现需要单独的 passive command，
并确定通信完全丢失时的最终行为。

### 10.4 Watchdog

至少需要监控：

- LowState 最近接收时间；
- 最新策略 target 的生成时间；
- 连续 CRC 失败次数；
- ONNX 推理异常；
- 所有 26 个 q/dq/action/target 是否 finite；
- pelvis roll/pitch 或 projected gravity 是否超过门限；
- 腿部电机 `motorstate` 错误码；
- command writer 实际周期和 deadline miss。

## 11. 官方代码可以复用和不可直接复用的部分

### 11.1 可以复用的设计

来自官方 R1 SDK2 low-level 示例：

- 完整 26 个 DDS 槽位；
- HG LowCmd/LowState；
- CRC；
- 500 Hz writer；
- `mode=1`；
- 从 LowState 同步 `mode_machine`；
- MotionSwitcher ReleaseMode；
- pelvis IMU 和可选 secondary IMU；
- 电机错误码读取。

来自官方 MJLab 部署：

- Passive/FixStand/Policy FSM；
- FixStand 线性插值；
- projected gravity；
- ONNX action 到 position target；
- bad orientation 自动退出 Policy；
- action scale、默认姿态和策略匹配 PD。

### 11.2 不可直接复用的部分

官方 MJLab R1 deploy 是 24-DoF velocity policy，映射为：

```text
[0..13, 15..19, 22..26]
```

它没有：

- head pitch/yaw 29/30；
- ASAP 26 维 action 顺序；
- ASAP 425 维 phase motion-tracking observation；
- ASAP 的四帧 history；
- 固定 motion phase；
- 当前 R1 训练侧的完整头部 contract。

因此官方代码只能作为低层通信和安全框架参考，不能直接替换 ASAP R1 部署实现。

## 12. 建议修改和新增的仓库文件

### 12.1 新增

```text
sim2real/config/r1_26dof.yaml
sim2real/rl_policy/r1_motion_tracking.py
sim2real/utils/r1_safety.py
tests/sim2real/test_r1_joint_mapping.py
tests/sim2real/test_r1_observation.py
tests/sim2real/test_r1_command_encoding.py
tests/sim2real/test_r1_safety.py
docs/r1_sim2real_deployment.md
```

### 12.2 修改

```text
sim2real/utils/robot.py
sim2real/utils/state_processor.py
sim2real/utils/command_sender.py
sim2real/rl_policy/base_policy.py
```

不建议直接把 R1 逻辑塞进 `deepmimic_dec_loco_height.py`。该文件同时耦合了 G1 29DoF、
12/17 上下身划分、G1 locomotion policy、多个 G1 mimic policy 和 G1-specific upper-body
姿态。R1 当前目标是单个完整 26-DoF phase motion-tracking policy，应使用独立入口。

## 13. 必须先完成的离线测试

### 13.1 Joint mapping

- 26 个 joint name、policy index 和 DDS index 一一对应；
- 头部必须映射到 29/30；
- 映射无重复、无越界；
- 未使用槽位保持 mode 0；
- 读取和命令发送使用完全相同的映射。

### 13.2 Observation golden test

建议从 HumanoidVerse 训练环境导出一个轻量 `.npz` fixture：

```text
base quaternion
base angular velocity
26 q
26 dq
previous action
phase
history
最终 425 维 actor observation
```

将相同原始状态输入部署 observation builder，并执行逐元素比较：

```python
np.testing.assert_allclose(deploy_obs, train_obs, rtol=1e-5, atol=1e-6)
```

### 13.3 ONNX parity

同一个 425 维 observation 分别输入 PyTorch actor 和导出的 ONNX：

```text
max absolute action error < 1e-4
```

### 13.4 Command encoding

使用 fake LowCmd 验证：

- 26 个 target 写入正确 DDS slot；
- 29/30 的 head KP/KD 和 q 正确；
- 未使用槽位未被启用；
- `mode_pr=0`；
- `mode_machine` 来源于最新有效 LowState；
- CRC 在所有字段填充完成后计算。

### 13.5 Safety tests

覆盖：

- LowState timeout；
- stale target；
- CRC 错误；
- NaN/Inf action；
- position limit；
- action rate limit；
- bad orientation；
- 用户急停；
- writer thread exception。

## 14. 推荐实施阶段

### 阶段 1：离线部署核心

目标：

- R1 配置和 joint mapping；
- 425 维 observation builder；
- fake LowState/LowCmd；
- FSM、CRC 接口和 watchdog；
- 单元测试全部通过。

不需要真机或 R1 ONNX，可使用 fake policy 验证控制链。

### 阶段 2：R1 Sim2Sim

目标：

- 引入或引用官方 `unitree_mujoco` R1 scene；
- 500 Hz DDS bridge 和 50 Hz policy 双频闭环；
- 逐关节验证头部、腰部和手臂映射；
- 完成 observation golden comparison；
- 使用真实 R1 ONNX 完成完整 motion。

官方 mesh、视频、日志和模型不提交 Git，只记录本地路径和生成命令。

### 阶段 3：只读真机状态

目标：

- 不创建 LowCmd Publisher；
- 读取并校验 CRC；
- 验证 26 个关节状态；
- 验证 pelvis IMU、secondary IMU、遥控器和 mode_machine；
- 人工单关节移动验证策略索引。

### 阶段 4：吊装低层控制

目标：

- 明确确认后 ReleaseMode；
- Passive；
- 低增益 FixStand；
- 一次一个关节、约 `0.02 rad` 小幅目标测试；
- 最后才启用 ONNX。

### 阶段 5：策略真机验证

目标：

- 吊装状态执行低动态动作；
- 检查 action saturation、IMU、跟踪误差、通信 jitter；
- 评估 domain randomization、关节零点、延迟和 delta-action 需求；
- 通过安全门槛后才考虑落地测试。

## 15. 当前本机阻塞项

本次检查发现：

- 当前仓库没有 R1 ONNX/checkpoint；
- 当前仓库没有已生成的 R1 walk motion；
- `asap` 和 `asap-r1-retarget` 环境均未安装 `unitree_sdk2py`；
- 两个环境均未安装 `rclpy`；
- 两个环境已有 `onnxruntime`、NumPy、SciPy 和 PyYAML；
- 当前网卡没有 `192.168.123.x` 的 R1 有线网络地址；
- 当前 R1 训练 preset 使用 `NO_domain_rand`，不能据此认定策略已经具备真机鲁棒性。

因此当前可以立即开展阶段 1 的离线实现和测试，但不能完成真实 ONNX 集成、R1 DDS
连接或真机策略验证。

## 16. 实现难度评估

| 工作 | 难度 | 主要不确定性 |
|---|---|---|
| 配置、映射和 fake DDS 测试 | 中等 | 主要是接口重构和兼容 G1 |
| 425 维 observation 完全复现 | 中高 | sorted key、history 时序、phase 和四元数 |
| 500/50 Hz 双频命令链 | 中高 | Python 调度、线程安全、watchdog |
| R1 Sim2Sim | 中高 | 官方 scene 接入、DDS bridge、模型一致性 |
| 吊装真机低层控制 | 高 | 固件、模式、增益、通信和操作安全 |
| 稳定落地完成动作 | 高 | 策略鲁棒性、sim-to-real gap 和训练质量 |

仅完成可测试的离线部署代码，预计为数个工程日；完成安全吊装联调通常还需要数个工程日；
稳定落地部署可能需要重新训练、domain randomization、系统辨识或 delta-action，时间从一周
到数周不等。

## 17. 官方参考链接

- [Unitree SDK2 R1 low-level example](https://github.com/unitreerobotics/unitree_sdk2/blob/21d0a3b2c46ee48c8fdf2783becb6be3beb0a59b/example/r1/low_level/r1_ankle_swing_example.cpp)
- [Unitree SDK2 R1 joint indices](https://github.com/unitreerobotics/unitree_sdk2/blob/21d0a3b2c46ee48c8fdf2783becb6be3beb0a59b/include/unitree/dds_wrapper/robots/r1/defines.h)
- [Unitree SDK2 Python](https://github.com/unitreerobotics/unitree_sdk2_python/tree/e4cd91f051aaa77a70600e3d2bf7f50889db1980)
- [Python HG default messages](https://github.com/unitreerobotics/unitree_sdk2_python/blob/e4cd91f051aaa77a70600e3d2bf7f50889db1980/unitree_sdk2py/idl/default.py)
- [Python HG CRC](https://github.com/unitreerobotics/unitree_sdk2_python/blob/e4cd91f051aaa77a70600e3d2bf7f50889db1980/unitree_sdk2py/utils/crc.py)
- [Python recurrent thread](https://github.com/unitreerobotics/unitree_sdk2_python/blob/e4cd91f051aaa77a70600e3d2bf7f50889db1980/unitree_sdk2py/utils/thread.py)
- [Official R1 MJLab deploy parameters](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/1425b15f73bd4095f0df53709d7c389c3eb9e790/deploy/robots/r1/config/policy/velocity/v0/params/deploy.yaml)
- [Official R1 MJLab controller](https://github.com/unitreerobotics/unitree_rl_mjlab/tree/1425b15f73bd4095f0df53709d7c389c3eb9e790/deploy/robots/r1)
- [Official R1 MuJoCo model](https://github.com/unitreerobotics/unitree_mujoco/tree/ae6a8403e272733e9996ef59990880330496177f/unitree_robots/r1)

## 18. 后续实现验收门槛

在创建真实 `rt/lowcmd` Publisher 之前，至少必须满足：

1. 26 个策略关节与 DDS 映射测试全部通过；
2. 头部 action 14/15 明确映射到 DDS 29/30；
3. 425 维 observation 与训练环境 golden fixture 逐元素一致；
4. PyTorch 和 ONNX action 输出满足误差门槛；
5. 未使用 DDS 槽位保持禁用；
6. LowState CRC、超时和 mode_machine 检查通过；
7. Passive/FixStand/Fault 状态可以在 fake DDS 和 Sim2Sim 中触发；
8. 急停不依赖策略线程仍然正常运行；
9. 真机首次测试采用吊装、低增益、单关节小幅动作和现场硬急停。

上述门槛未通过时，不应启用 R1 电机控制。
