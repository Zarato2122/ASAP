# A4500 新对话交接：R1 低速行走仿真训练

## 给新对话的任务定义

环境恢复和基础依赖检查完成后，继续 ASAP 到 Unitree R1 EDU（无灵巧手）的迁移。
不要训练 G1 基线，不要修改 ASAP 核心 task、reward、observation 或 PPO 代码，也不要开始
delta-action、Sim2Sim、真机部署或多动作训练。当前只使用完整 26-DoF R1，包括两个头部
关节。先将 ASAP 自带的单条低速行走 SMPL 动作重定向到 R1，再做可视化检查、A4500
上的小规模训练 smoke test，最后启动单动作 motion-tracking 短训练并形成轻量报告。

## 已知状态

- 机器人：Unitree R1 EDU，无灵巧手，完整 26 DoF。
- 动作顺序：12 个腿部关节、2 个腰部关节、2 个头部关节、10 个手臂关节。
- 头部是策略 action 的第 14、15 号索引，不能冻结或从 reference 中删除。
- R1 YAML、URDF、MJCF、mesh、SMPL neutral 模型和 shape fitting 结果已经准备好。
- R1 shape fitting 已通过，输出为
  `humanoidverse/data/shape/r1/shape_optimized_v1.pkl`，最终报告 loss 为
  `28.622 mm`。
- 26-DoF Isaac Gym/PPO 接口已在源主机通过 16 environments、1 PPO iteration 验证；
  actor observation 为 425，critic observation 为 620，action 为 26。
- 真正的 R1 行走 motion PKL 尚未生成。源主机曾启动 1000 轮拟合，但没有产生可用输出，
  因此必须在 A4500 主机重新运行，不能把 smoke motion 当成行走训练数据。

## 当前仿真训练目标

首阶段不是训练通用速度指令行走，而是训练一个 phase-based motion-tracking 策略，在
Isaac Gym 平地环境中重复跟踪一条固定的低速行走 reference：

```text
humanoidverse/data/motions/raw_tairantestbed_smpl/video_walk_level1_filter_amass.npz
```

该动作共 152 帧、30 Hz、约 5.03 秒，root 前进约 1.77 m，平均速度约 0.38 m/s。
策略需要控制全部 26 个关节，稳定完成整个动作周期，跟踪 pelvis、双脚、躯干、双臂和
头部姿态，并避免跌倒、脚部明显穿地或长时间滑动、关节越限以及数值异常。

本阶段的成功定义如下：

1. 生成结构正确、数值有限、没有关节越限的 R1 专属 motion PKL。
2. MuJoCo 可视化中动作方向和肢体对应正确，双脚接触合理，头部没有固定、抖动或翻转。
3. A4500 上 16 environments 的 1-iteration smoke test 完成，observation/action 维度与
   已知值一致，reward、rollout 和 PPO update 均无 NaN/Inf。
4. 以最多 1024 environments 开始单动作短训练；策略能够逐步延长 episode，并最终在
   无外部扰动的平地评估中完成完整的 5.03 秒 reference，而不是因 tracking-far 或跌倒
   提前终止。
5. 记录完整动作完成率、episode length、总 reward，以及 pelvis、feet、head 的 tracking
   error。`>=90%` 完整动作完成率可作为进入多动作或 domain randomization 之前的阶段性
   门槛；它是本项目的工程验收目标，不是 ASAP 官方论文指标。

## 环境就绪后的执行顺序

所有命令都从恢复后的 ASAP 仓库根目录运行。先确认当前分支和 runtime assets：

```bash
git status --short --branch
test -f humanoidverse/data/smpl/SMPL_NEUTRAL.pkl
test -f humanoidverse/data/shape/r1/shape_optimized_v1.pkl
test -f humanoidverse/data/robots/r1/R1.urdf
test -f humanoidverse/data/robots/r1/r1_fitmotionONLY.xml
test -f humanoidverse/data/motions/raw_tairantestbed_smpl/video_walk_level1_filter_amass.npz
```

### 1. 重新生成单条 R1 行走 motion

进入安装了 `SMPLSim`、`smplx` 和 MuJoCo 的 retargeting 环境，然后运行：

```bash
python scripts/data_process/fit_smpl_motion.py \
  +robot=r1/r1 \
  +input_motion_file=humanoidverse/data/motions/raw_tairantestbed_smpl/video_walk_level1_filter_amass.npz \
  +output_motion_dir=humanoidverse/data/motions/r1/TairanTestbed/singles \
  +fitting_iterations=1000
```

预期输出：

```text
humanoidverse/data/motions/r1/TairanTestbed/singles/0-motions_raw_tairantestbed_smpl_video_walk_level1_filter_amass.pkl
```

至少检查：motion 数量为 1、`fps == 30`、帧数为 152、`dof` 最后一维为 26、所有数组
均为 finite、关节值位于 R1 配置的 limits 内。motion PKL 是可再生成的大型实验产物，
只记录本地路径和摘要，不提交 Git。

### 2. 可视化重定向结果

在有图形显示的会话运行：

```bash
python scripts/vis/vis_q_mj.py \
  +robot=r1/r1 \
  +visualize_motion_file=humanoidverse/data/motions/r1/TairanTestbed/singles/0-motions_raw_tairantestbed_smpl_video_walk_level1_filter_amass.pkl
```

逐项检查 pelvis 高度与朝向、左右腿是否对应、膝盖弯曲方向、脚底接触和滑动、躯干姿态、
手臂是否穿过身体，以及 head pitch/yaw 是否随 reference 正常运动。可视化不通过时，优先
修正 R1 motion config、joint correspondence 或拟合参数；不要通过修改训练核心代码掩盖
错误的 motion。

### 3. 在 A4500 上做训练 smoke test

进入安装了 Isaac Gym 和 ASAP 的训练环境。使用刚生成的 motion，而不是 standing/head-sweep
smoke PKL：

```bash
MOTION_PKL=humanoidverse/data/motions/r1/TairanTestbed/singles/0-motions_raw_tairantestbed_smpl_video_walk_level1_filter_amass.pkl
CUDA_VISIBLE_DEVICES=0 python humanoidverse/train_agent.py \
  +exp=r1_26dof_motion_tracking \
  num_envs=16 \
  project_name=R1WalkSmoke \
  experiment_name=R1_26DoF_Walk_OneIteration \
  headless=True \
  use_wandb=False \
  algo.config.num_learning_iterations=1 \
  algo.config.num_steps_per_env=8 \
  robot.motion.motion_file=$MOTION_PKL
```

确认 action 为 26、actor observation 为 425、critic observation 为 620，并确认 simulator
初始化、rollout、全部 reward、PPO update 和 checkpoint save 都能完成。若失败，先处理
A4500 环境或 asset path 问题，不要直接启动长训练。

### 4. 启动单动作短训练

smoke test 通过后，从 `num_envs=1024` 开始，不要直接使用配置默认的 4096。A4500 只有
20 GB 显存；若发生 OOM，依次降到 512、256。保持 `NO_domain_rand`，先判断策略是否能学习
干净的 reference：

```bash
MOTION_PKL=humanoidverse/data/motions/r1/TairanTestbed/singles/0-motions_raw_tairantestbed_smpl_video_walk_level1_filter_amass.pkl
CUDA_VISIBLE_DEVICES=0 python humanoidverse/train_agent.py \
  +exp=r1_26dof_motion_tracking \
  num_envs=1024 \
  project_name=R1WalkTracking \
  experiment_name=R1_26DoF_Walk_Level1 \
  headless=True \
  use_wandb=False \
  algo.config.num_learning_iterations=1000 \
  robot.motion.motion_file=$MOTION_PKL
```

先观察前 50 至 100 iterations 的显存、吞吐、episode length、termination 和 reward 趋势。
若 episode length 和 tracking reward 完全没有改善，应停止并检查 motion/坐标系/reward，
不要仅靠增加训练时长。训练产生的 checkpoint、TensorBoard events 和大日志不提交 Git。

## 训练完成前不要开展的工作

- 不跑 G1 baseline，也不使用 G1 motion PKL 训练 R1。
- 不把头部降回固定关节或 24-DoF；当前 contract 是完整 26-DoF。
- 不同时重定向全部 ASAP 动作；先让 `walk_level1` 单动作闭环通过。
- 不开启 domain randomization、外部扰动或复杂地形。
- 不实现 delta-action、R1 DDS joint mapping、Sim2Sim 或真机部署。
- 不把 4096 environments 作为 A4500 的起始设置。

## 新对话应留下的交付物

每个可验证阶段使用独立分支、commit、push 和 PR。Git 中只提交必要代码/配置及轻量报告，
报告应记录命令、GPU、environment 数量、运行时间、关键维度、reward/episode 指标、输出路径、
限制和下一步。不要提交 motion PKL、checkpoint、原始数据、视频、大日志、mesh、SMPL 模型、
conda 环境或缓存。

建议阶段划分：

1. `R1 walk retarget validation`：motion PKL 本地生成且完成数值与可视化检查。
2. `A4500 walk training smoke`：16 environments、1 iteration 通过。
3. `R1 single-walk short training`：最多 1024 environments，记录学习曲线和完整动作完成率。

只有第三阶段证明单条低速行走能够稳定跟踪后，下一阶段才考虑增加行走动作、domain
randomization 和面向真机的控制接口。
