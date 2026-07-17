# ASAP R1 部署实现与操作指南

## 1. 推荐阅读顺序

如果目的是理解“ASAP 官方如何把已经训练好的策略部署到真机”，首先阅读仓库
[`README.md`](../README.md) 中的 **Sim2Sim/Sim2Real** 章节：

- Sim2Sim：`README.md` 的 `# Sim2Sim/Sim2Real -> ## Sim2Sim`；
- Sim2Real：`README.md` 的 `# Sim2Sim/Sim2Real -> ## Sim2Real`。

这是最直接的官方部署材料，但它面向 Unitree G1 29-DoF，不能作为 R1 的电机映射、
控制模式或安全操作说明原样执行。

理解本仓库 R1 迁移时，建议依次阅读：

1. [`docs/r1_sim2real_online_research.md`](r1_sim2real_online_research.md)：
   Unitree 官方 R1 资料、DDS 索引和接口依据；
2. 本文：当前代码完成度、可执行命令和部署门槛；
3. [`reproduction/r1-sim2real-offline-core.md`](../reproduction/r1-sim2real-offline-core.md)：
   离线部署核心的测试记录；
4. [`reproduction/r1-policy-contract-validation.md`](../reproduction/r1-policy-contract-validation.md)：
   checkpoint/ONNX 和 Isaac Gym 黄金观测验证结果。

连接机器人前，还必须通过浏览器核对与实际 R1 固件匹配的 Unitree 官方开发和安全说明。
本仓库文档不能替代机器人厂商的硬件操作手册。

## 2. 范围和安全结论

当前代码已经实现 R1 26-DoF 的离线部署核心，但尚未达到正式真机策略运行条件。

当前结论是：

```text
部署代码和接口契约：       已实现并离线验证
R1 MuJoCo Sim2Sim：       未实现
Unitree SDK 真实导入：     未验证
R1 LowState 真实订阅：     未验证
R1 FixStand 真机测试：     未验证
独立低增益策略档位：       未实现
正式策略闭环：             禁止执行
```

现有本地 R1 checkpoint 只完成一次 PPO iteration，引用动作是合成 standing smoke。
它们只能验证软件接口，不能用于驱动机器人。

## 3. 官方 ASAP 流程与 R1 实现的关系

ASAP README 中的 G1 部署主线是：

```text
准备部署环境和 Unitree SDK
  -> 使用已有 ONNX 运行 MuJoCo Sim2Sim
  -> G1 进入 Low-Level
  -> 配置以太网接口
  -> 运行同一策略程序
  -> 键盘切换初始站姿、locomotion 和 ASAP policy
```

R1 不能直接复用 G1 配置和控制程序，主要差异包括：

- R1 策略控制完整 26 DoF；
- HG DDS 消息具有 35 个 motor slot；
- 策略中的 head pitch/yaw 位于索引 14/15，但 DDS slot 是 29/30；
- R1 使用从 `LowState` 同步的 `mode_machine`；
- ankle 使用 `mode_pr=0` 的 pitch/roll 语义；
- R1 电机 enable mode、PD、限位和状态机不能使用 G1 硬编码值。

因此，本项目为 R1 增加了观察契约验证、默认只读、显式授权和失效关闭状态机。这些是
R1 工程安全措施，不是 ASAP README 原有的官方步骤。

## 4. 当前控制链

```text
rt/lowstate (35 slots)
  -> CRC、IMU、电机错误和数据有限性检查
  -> POLICY_TO_DDS 映射为 26 个策略关节
  -> 425 维 actor observation + 四帧 history
  -> 50 Hz ONNX actor
  -> 26 维 action
  -> default_q + action * 0.25
  -> action/位置/单步目标变化限制
  -> 26 维关节目标
  -> POLICY_TO_DDS 映射回 35-slot LowCmd
  -> 500 Hz rt/lowcmd writer
```

状态机为：

```text
DISCONNECTED -> PASSIVE -> FIX_STAND -> POLICY
                     \         \          \
                      +---------+-----------> FAULT
```

`FAULT` 不会被普通 Passive 请求清除。只有故障原因已经处理且仍有新鲜 LowState 时，
显式执行 `c` 才会回到 `PASSIVE`。

## 5. 已实现内容

### 5.1 配置与关节映射

文件：[`sim2real/config/r1_26dof.yaml`](../sim2real/config/r1_26dof.yaml)

包含：

- 26 个策略关节名称和顺序；
- 策略关节到 35-slot HG DDS 的映射；
- 默认站姿、Kp、Kd 和 passive damping；
- 位置、速度和力矩限制；
- 50 Hz policy、500 Hz writer；
- 425 维 observation 和 26 维 action；
- timeout、姿态和单步目标变化阈值。

关键映射：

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

未使用的 DDS slot 保持禁用：

```text
14, 20, 21, 27, 28, 31, 32, 33, 34
```

### 5.2 LowState 和 LowCmd

- [`sim2real/r1/state.py`](../sim2real/r1/state.py)：
  LowState CRC、IMU、关节数据和 motor error 校验；
- [`sim2real/r1/command.py`](../sim2real/r1/command.py)：
  policy/passive LowCmd 编码、限位、unused slot 清零和 CRC；
- [`sim2real/r1/unitree_transport.py`](../sim2real/r1/unitree_transport.py)：
  DDS 初始化、`rt/lowstate` 订阅、可选 `rt/lowcmd` 发布、MotionSwitcher 释放和
  外部 LowCmd publisher 探测。

这些路径已经使用 fake SDK/DDS 对象测试，尚未在真实 `unitree_sdk2py` 和 R1 网络上运行。

### 5.3 策略观测和运行时

- [`sim2real/r1/observation.py`](../sim2real/r1/observation.py)：
  425 维 observation、机体系角速度、projected gravity 和四帧 history；
- [`sim2real/r1/runtime.py`](../sim2real/r1/runtime.py)：
  FixStand、phase、ONNX inference、action/position/rate limit；
- [`sim2real/r1/safety.py`](../sim2real/r1/safety.py)：
  fail-closed 状态机；
- [`sim2real/rl_policy/r1_motion_tracking.py`](../sim2real/rl_policy/r1_motion_tracking.py)：
  离线、只读和显式真机命令入口。

### 5.4 ONNX 和训练/部署契约

- [`sim2real/r1/policy_export.py`](../sim2real/r1/policy_export.py)：
  从 ASAP PPO checkpoint 重建 `425 -> 512 -> 256 -> 128 -> 26` actor，原子导出
  ONNX，并比较 PyTorch/ONNX Runtime；
- [`sim2real/r1/observation_fixture.py`](../sim2real/r1/observation_fixture.py)：
  将可信 Isaac Gym rollout 转成黄金 observation fixture；
- [`tests/fixtures/r1_isaac_actor_observation_smoke.json`](../tests/fixtures/r1_isaac_actor_observation_smoke.json)：
  当前轻量黄金 fixture。

已测结果：

```text
PyTorch/ONNX 最大绝对误差：       2.09e-7
Isaac Gym/部署观测最大绝对误差：  3.58e-7
完整单元测试：                    45/45 PASS
```

## 6. 部署前的强制门槛

以下门槛必须按顺序通过。任何一步失败都不能跳到后续真机命令阶段。

### Gate A：离线代码回归

从仓库根目录执行：

```bash
conda run -n asap python -m unittest discover \
  -s tests -t . -p 'test_*.py'

conda run -n asap python -m compileall -q sim2real tests

conda run -n asap python \
  sim2real/rl_policy/r1_motion_tracking.py \
  --offline-smoke \
  --offline-smoke-steps 100

conda run -n asap python -m sim2real.r1.observation_fixture compare \
  --fixture tests/fixtures/r1_isaac_actor_observation_smoke.json
```

预期：

```text
45 tests PASS
offline smoke PASS
golden fixture passed=true
```

### Gate B：准备正式 R1 策略

正式 checkpoint 必须来自同一套 R1 26-DoF 配置、真实重定向动作和完成验收的训练任务。
不要使用以下 smoke checkpoint：

```text
logs/ASAPR1Smoke/.../model_1.pt
```

导出正式 ONNX：

```bash
conda run -n asap python -m sim2real.r1.policy_export \
  --checkpoint <R1_TRAINED_CHECKPOINT.pt> \
  --output /tmp/r1_policy.onnx \
  --summary /tmp/r1_policy.summary.json \
  --verification-samples 64 \
  --seed 20260717
```

必须检查 summary：

```text
verdict == pass
observation_dim == 425
action_dim == 26
checkpoint/config/onnx SHA-256 已记录
PyTorch/ONNX 误差满足 atol/rtol
```

ONNX 和 checkpoint 是大型/可再生成实验产物，只记录本地路径和哈希，不提交 Git。

### Gate C：生成正式策略的黄金观测

使用同一 checkpoint、同一 reference motion，在 Isaac Gym evaluation 中关闭全部观测噪声，
通过 `save_motion` 采集连续 rollout。然后执行：

```bash
conda run -n asap python -m sim2real.r1.observation_fixture create \
  --rollout <TRUSTED_ISAAC_ROLLOUT.pkl> \
  --output /tmp/r1_policy_golden.json \
  --reference-motion <R1_REFERENCE_MOTION.pkl> \
  --checkpoint <R1_TRAINED_CHECKPOINT.pt> \
  --trusted-input \
  --observation-noise-disabled \
  --compared-frames 32
```

`--trusted-input` 只允许用于本机生成且来源可信的 joblib/pickle；加载不可信 pickle 可能执行代码。

必须达到：

```text
passed == true
first_failure_frame == null
first_failure_index == null
```

### Gate D：R1 MuJoCo Sim2Sim

**当前阻塞：本仓库尚未实现 R1 MuJoCo Sim2Sim harness。**

因此目前不能进入 Gate E。后续 harness 至少必须验证：

- 使用官方 R1 scene/asset；
- MuJoCo joint order 显式映射到 26 维 policy order；
- policy 50 Hz、physics/writer 频率与训练契约一致；
- observation、phase、history 与黄金 fixture 一致；
- action scale、PD、ankle PR 语义一致；
- reference 完整完成率和跟踪误差达标；
- 无 NaN/Inf、越限、跌倒、明显穿地或不受控振荡；
- Passive、FixStand、Policy、Fault 转移可重复；
- 软件停止和独立急停路径都有效。

### Gate E：专用部署环境和固定 SDK

建议使用独立环境，不在训练环境内混装 SDK：

```bash
mamba create -n asap_r1_deploy python=3.10
mamba activate asap_r1_deploy

git clone https://github.com/unitreerobotics/unitree_sdk2_python.git \
  /tmp/unitree_sdk2_python
cd /tmp/unitree_sdk2_python
git checkout e4cd91f051aaa77a70600e3d2bf7f50889db1980
pip install -e .
```

然后安装本项目部署运行所需的 NumPy、PyYAML 和 ONNX Runtime。最终依赖版本应固化成环境
配置；该部署环境当前尚未在本机创建和验证。

## 7. 真机只读 LowState 测试

### 7.1 前置条件

必须满足：

- Gate A-D 全部通过；
- 由机器人负责人确认 R1 型号、固件和 Low-Level 进入/退出方法；
- 操作者能够立即使用独立于策略进程的物理/遥控急停；
- PC 通过专用有线网卡连接 R1；
- 确认网卡名称和 IP，不使用 Wi-Fi 或不确定的接口；
- 现场没有其他低层控制程序。

查看网卡：

```bash
ip -br address
```

### 7.2 启动只读入口

不要提供 `--enable-real`：

```bash
python sim2real/rl_policy/r1_motion_tracking.py \
  --config sim2real/config/r1_26dof.yaml \
  --interface <R1_WIRED_INTERFACE> \
  --log-level INFO
```

该模式会：

- 初始化 DDS；
- 订阅 `rt/lowstate`；
- 校验 CRC 和状态；
- 将 35-slot motor state 映射为 26 维 policy order；
- 不释放 MotionSwitcher；
- 不创建 `rt/lowcmd` publisher。

交互终端中只使用：

```text
s  查看 state/fault/是否收到 LowState
q  退出
```

不要在只读验收中按 `i` 或 `p`，即使该模式不会发布命令，也应保持操作语义清晰。

### 7.3 当前只读验收限制

当前 `s` 只显示状态摘要，不输出 26 个关节、IMU、CRC 统计和 motor error 明细。因此代码已具备
只读订阅基础，但还不能完成正式的逐关节真机验收。进入真机阶段前应增加只读 telemetry
summary/record 工具，并逐项核对：

- 机器人静止时 26 个 `q/dq` 的量级和符号；
- 手动缓慢移动单关节时 policy index、joint name、DDS slot 一致；
- head pitch/yaw 对应 DDS 29/30；
- quaternion 顺序和 gyroscope 坐标系；
- `mode_machine` 稳定；
- CRC 丢弃率和消息周期；
- motor error 全部为 0。

## 8. 真机命令模式设计

以下命令展示当前实现的入口，不代表现在已经允许执行。

```bash
python sim2real/rl_policy/r1_motion_tracking.py \
  --config sim2real/config/r1_26dof.yaml \
  --model /tmp/r1_policy.onnx \
  --motion-length <REFERENCE_LENGTH_SECONDS> \
  --interface <R1_WIRED_INTERFACE> \
  --enable-real \
  --log-level INFO
```

程序要求输入：

```text
ENABLE R1 LOW LEVEL
```

确认后才会：

1. 初始化 DDS；
2. 订阅 LowState；
3. 释放 MotionSwitcher；
4. 短暂探测是否已有外部 `rt/lowcmd` publisher；
5. 创建 500 Hz LowCmd writer；
6. 在 `PASSIVE`/`FAULT` 中发送零 Kp、阻尼保持命令。

交互命令：

```text
i  从当前关节位置用 3 秒插值进入 default_q
p  FixStand 完成后启动 50 Hz policy
o  请求 Passive；FAULT 状态不会被该命令清除
c  故障原因处理且 LowState 新鲜时显式清除 Fault
s  查看状态摘要
q  请求 Passive 并退出
```

### 8.1 当前已实现的故障条件

以下情况进入 `FAULT` 或拒绝激活：

- 没有 LowState 或 LowState 超过 0.05 秒；
- LowState/target/动作包含 NaN 或 Inf；
- LowState CRC 错误；
- motor error 非零；
- 关节位置或速度越限；
- 活动控制中 `mode_machine` 改变；
- FixStand/Policy 时机器人倾斜超过阈值；
- active target 超过 0.10 秒；
- ONNX 输入/输出维度错误；
- LowCmd writer 异常；
- 发现其他 LowCmd publisher；
- MotionSwitcher 检查或释放失败。

### 8.2 尚未实现的真机安全能力

在补齐以下内容前，不得执行上述真机命令：

- R1 MuJoCo Sim2Sim 验收；
- 只读 telemetry 记录和逐关节映射验收；
- 独立低增益配置档位和 gain/action scale 分级放量；
- 比 0.25 秒 DDS 探测更可靠的 LowCmd 单一进程所有权机制；
- 500 Hz writer 在部署机上的 jitter/watchdog 测量；
- 机器人固件和 SDK 兼容性验证；
- 吊装 FixStand 测试；
- 独立硬件急停演练；
- 正式训练、黄金观测验证并通过策略质量验收的 R1 ONNX。

软件命令 `o` 不是独立硬件急停。如果 Python、DDS、操作系统或 PC 失效，键盘命令可能无法执行。
当前外部 LowCmd publisher 检查也只是启动时的短窗口探测，不能证明运行期间永远没有第二个
publisher；现场仍必须通过进程和网络管理保证 LowCmd 的唯一所有权。

## 9. 计划中的真机放量顺序

这是后续验收计划，不是当前已完成结果：

```text
1. LowState 只读和逐关节映射
2. 吊装 Passive damping
3. 吊装、低增益 FixStand
4. 吊装、低 action scale 的短时 policy
5. 逐级提高 gain/action scale 和运行时间
6. 有保护支撑的落地站立
7. 低动态单动作闭环
8. 满足稳定性和急停验收后正式闭环
```

每一级都必须记录配置 SHA、ONNX SHA、固件/SDK 版本、网卡、频率、故障、最大关节偏差、
姿态、运行时长和停止结果。失败后回到 Passive/硬件安全状态，不在现场临时放宽限位或关闭检查。

## 10. 当前测试和本地产物

已通过：

```text
45/45 Python unit tests
Python compileall
100-step offline runtime smoke
PyTorch/ONNX numerical comparison
Isaac Gym/deployment golden observation comparison
```

当前测试覆盖 fake DDS/SDK 对象，不覆盖真实机器人网络。

未提交的大型/可再生成产物包括：

```text
logs/ASAPR1Smoke/.../model_1.pt
logs/ASAPR1Smoke/.../motions/r1_contract_*.pkl
/tmp/asap-r1-model-1-smoke-atomic.onnx
/tmp/asap-r1-model-1-smoke-atomic.summary.json
/tmp/asap-r1-26dof-training-assets/*.pkl
```

这些 smoke 产物不能作为正式 R1 部署模型。

## 11. 关键来源版本

R1 设计结论固定到以下官方版本：

| 来源 | Commit | 用途 |
|---|---|---|
| `unitreerobotics/unitree_sdk2` | `21d0a3b2c46ee48c8fdf2783becb6be3beb0a59b` | 低层流程、索引、CRC、MotionSwitcher |
| `unitreerobotics/unitree_sdk2_python` | `e4cd91f051aaa77a70600e3d2bf7f50889db1980` | Python HG DDS API |
| `unitreerobotics/unitree_rl_mjlab` | `1425b15f73bd4095f0df53709d7c389c3eb9e790` | R1 policy deployment 结构和参数 |
| `unitreerobotics/unitree_mujoco` | `ae6a8403e272733e9996ef59990880330496177f` | R1 MuJoCo scene 和资产 |

实际真机测试前必须重新核对当前固件、SDK 和机器人型号是否仍与这些版本契约一致。
