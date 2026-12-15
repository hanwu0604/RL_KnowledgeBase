# HIL-SERL 核心笔记：异步闭环架构、SAC / RLPD 数学底座与仿真到真机实操

> 面向强化学习与机器人算法工程师的 HIL-SERL（Human-in-the-Loop Sample-Efficient Reinforcement Learning）技术速查与工程落地指南。在线交互式工作台见 [HIL-SERL Workbench（GitHub Pages）](https://hanwu0604.github.io/RL_KnowledgeBase/hil-serl/web/hil-serl-workbench.html)（源码：[hil-serl-workbench.html](../web/hil-serl-workbench.html)）。

---

## 1. 方法定位与异步 Actor–Learner 系统闭环

**HIL-SERL** 以 **SAC（Soft Actor-Critic）** 与 **RLPD（RL with Prior Data）** 为训练底座，叠加 **人工在环纠偏（Human-in-the-Loop, HiL）**、**异步 Actor–Learner 解耦** 与 **视觉二元奖励分类器**，专门针对样本昂贵、接触密集、精度敏感的真实机器人操作任务（如插孔、翻折、精密装配等）。

### 1.1 四大核心模块与数据流

```mermaid
flowchart LR
    subgraph ActorNode["1. 执行与安全交互层 (Actor / Robot & HiL Loop)"]
        OBS["多模态观测 s_t\n(本体状态 + 多视角图像/触觉)"]
        POL["本地策略副本 pi_theta"]
        ARB["仲裁器 & 安全护栏\n(手柄/SpaceMouse 接管 + 力限/工作空间边界)"]
        ENV["真机 / 仿真环境"]
        OBS --> POL --> ARB --> ENV --> OBS
    end

    subgraph Buffers["2. 双池经验存储层 (Dual Replay Buffers)"]
        PRIOR["Prior / Demo Buffer\n(离线高质量示教)"]
        ONLINE["Online Buffer\n(在线交互 + 人工纠偏)"]
        MIX["对称采样 Batch\n(如 50% Prior + 50% Online)"]
        PRIOR --> MIX
        ONLINE --> MIX
    end

    subgraph Reward["3. 奖励与边界判定层"]
        CLS["二元奖励分类器\nr_t in {0, 1}"]
        TERM["边界拆分\nterminated vs truncated"]
    end

    subgraph LearnerNode["4. 异步高 UTD 训练引擎 (Learner: SAC / RLPD)"]
        CRITIC["Critic 集成 (带 LayerNorm)\nSoft TD-Target + MSBE Loss"]
        ACTOR_UPD["Actor 重参数化更新\n+ 自适应温度 alpha"]
    end

    ENV -->|"原始转移 (s, a_exec, s')"| Reward
    Reward -->|"带 r 与 terminated 标志"| ONLINE
    MIX -->|"高 UTD 梯度更新"| LearnerNode
    ACTOR_UPD -->|"周期性权重同步 theta"| POL
```

1. **执行与安全交互层（Actor / Robot & HiL Loop）**
   - 以固定控制频率（典型 10 Hz）采集关节/末端本体状态与腕部/第三人称图像观测。
   - 策略输出连续动作后，必须经过 **安全护栏**（末端工作空间包络裁剪、速度/加速度限幅、柔顺阻抗与力/力矩阈值保护）与 **人工干预仲裁器**。
   - **关键工程细节**：当操作员通过 SpaceMouse、手柄或遥操作介入时，仲裁器标记 `is_intervention = True` 并直接下发人工动作 $a_{\text{human}}$；写入回放池的动作必须是 **实际执行的动作 $a_{\text{exec}}$**（而非被覆盖的策略输出），以便 Critic 准确评估纠偏轨迹的真实价值。

2. **双池经验存储层（Dual Replay Buffers）与对称采样**
   - **Prior Buffer（Offline / Demo Buffer）**：存放预先采集的少量高质量成功示教（通常 20–50 条轨迹），训练过程中只读或仅追加高价值人工纠偏数据。
   - **Online Buffer**：持续接收 Actor 的在线探索轨迹与人工在环纠偏片段。
   - **对称采样（Symmetric Sampling, RLPD 核心机制）**：每次梯度更新从两个缓冲区按固定比例（默认 50% Prior + 50% Online）独立采样后拼接为单个 mini-batch。其工程作用在于：
     - 防止在线交互数据量迅速增长后稀释早期稀疏的正样本示教；
     - 在策略尚未学会稳定成功前，持续为 Critic 提供高回报锚点，抑制 Q 值坍塌。

3. **异步高 UTD 训练引擎（Learner: SAC / RLPD Engine）**
   - Learner 独立进程/GPU 运行，完全解耦于 Actor 的实时控制节拍，避免梯度反传阻塞机器人控制频率。
   - 通过 **高 UTD（Update-to-Data Ratio，常见 4–20）** 充分榨取每一步真实交互样本的信息，并每隔 $K$ 步（或按固定时间间隔）向 Actor 推送最新策略参数 $\theta$。

4. **奖励信号与边界判定层（Reward Classifier & Episode Boundary）**
   - **二元奖励分类器**：在真实操作中很难手写稠密几何奖励，HIL-SERL 通常使用冻结（或微调）视觉骨干网络 + 轻量 MLP 二分类头，基于正/负关键帧训练奖励分类器，输出稀疏二元奖励 $r_t \in \{0, 1\}$（达到成功置信阈值时记 $r_t = 1$）。
   - **严格区分 `terminated` 与 `truncated`（Gymnasium 语义）**：

| 边界类型 | 触发条件 | 自举掩码 $d_{\text{term}}$ | TD-Target 处理逻辑 | 常见 Bug 后果 |
| :--- | :--- | :---: | :--- | :--- |
| **`terminated`** | 任务真正成功、不可逆失败或触发致命安全中止 | $1$ | $y = r$，清零后续未来价值自举 | 若误设 $d=0$，终止态后仍叠加未来 Q 值，引发 Q 值无限膨胀 |
| **`truncated`** | 达到最大步数（TimeLimit）被强行截断 | $0$ | 保留 $\gamma \left(\min Q_{\bar{\phi}} - \alpha \log \pi\right)$ | 若将超时混同为 `terminated`（误设 $d=1$），会导致策略低估临近成功但未走完的轨迹 |

---

## 2. SAC / RLPD 数学底座：网络结构、软 TD-Target 与三大 Loss

HIL-SERL 的算法更新核心沿用最大熵强化学习（SAC）框架，并引入 RLPD 针对高 UTD 与离线先验数据的稳定性增强设计。

### 2.1 Actor 策略网络（Squashed Gaussian + Reparameterization）

Actor 网络 $\pi_\theta(a \mid s)$ 为每个连续动作维度输出高斯分布均值 $\mu_\theta(s)$ 与对数标准差 $\log \sigma_\theta(s)$（通常裁剪在 $[\log \sigma_{\min}, \log \sigma_{\max}]$，如 $[-5, 2]$ 区间内防止方差爆炸或坍塌）。

1. **重参数化采样（Reparameterization Trick）**：
   $$u = \mu_\theta(s) + \sigma_\theta(s) \odot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$$
   $$\tilde{a} = \tanh(u) \in (-1, 1)^{d_a}$$
   使梯度能够穿过随机采样节点直接回传到策略参数 $\theta$。

2. **$\tanh$ 压缩的 Jacobian 对数概率修正**：
   由于 $\tanh$ 是非线性变量变换，真实动作概率密度必须减去雅可比行列式的对数项：
   $$\log \pi_\theta(\tilde{a} \mid s) = \log \mathcal{N}\left(u \mid \mu_\theta(s), \operatorname{diag}(\sigma_\theta^2(s))\right) - \sum_{i=1}^{d_a} \log\left(1 - \tanh^2(u_i) + \varepsilon\right)$$
   工程实现中为避免 $|u_i|$ 较大时 $1 - \tanh^2(u_i)$ 下溢为 0，常用数值稳定等价式：
   $$\log\left(1 - \tanh^2(u_i)\right) = 2\left(\log 2 - u_i - \operatorname{softplus}(-2u_i)\right)$$

### 2.2 多 Critic 集成（Ensemble + LayerNorm + 子集取最小）

- **Critic 集成**：维护 $N$ 个结构相同、独立初始化的 Q 网络 $\{Q_{\phi_1}, \dots, Q_{\phi_N}\}$（RLPD 经典配置为 $N = 10$，轻量真机复现常见 $N \in \{2, 5, 10\}$），以及对应的 Target 网络 $\{Q_{\bar{\phi}_1}, \dots, Q_{\bar{\phi}_N}\}$。
- **LayerNorm 稳定高 UTD**：在 Critic MLP 隐藏层中加入 **LayerNorm**（位于线性层后、激活函数前），可显著抑制高 UTD 更新下的特征尺度漂移与梯度爆炸，是 RLPD 区别于原版 SAC 的关键工程改动。
- **子集取最小（Random Subset Min / Clipped Double-Q 泛化）**：每次计算目标值时，从 $N$ 个 Target Critic 中随机无放回抽取大小为 $M$（常取 $M = 2$）的子集 $\mathcal{S} \subset \{1, \dots, N\}$ 取最小值，有效压制最大化偏差（overestimation bias）。
- **视觉编码器梯度隔离**：当观测包含图像时，通常仅让 Critic 的 MSBE Loss 梯度更新（或微调）共享视觉编码器，对 Actor 输入的图像特征执行 `stop_gradient`，避免策略噪声破坏表征空间。

### 2.3 软 TD-Target（Soft TD Target）

给定混合 batch 中的转移 $(s, a, r, s', d_{\text{term}})$，先由当前策略采样下一动作 $a' \sim \pi_\theta(\cdot \mid s')$，计算软 TD 目标值：

$$y = r + \gamma (1 - d_{\text{term}})\left(\min_{j \in \mathcal{S}} Q_{\bar{\phi}_j}(s', a') - \alpha \log \pi_\theta(a' \mid s')\right)$$

- 熵修正项 $-\alpha \log \pi_\theta(a' \mid s')$（由于连续分布常见 $\log \pi < 0$，该项通常为正的探索奖励）确保价值函数满足 **Soft Bellman 方程**。
- 当且仅当 `terminated == True` 时 $d_{\text{term}} = 1$；计算 $y$ 时全程包裹 `torch.no_grad()`（阻断梯度回传至 Target 网络与当前策略）。

### 2.4 三大核心损失函数与目标网络软更新

1. **Critic MSBE Loss（均方 Bellman 误差）**
   对集成中每个 Critic $j \in \{1, \dots, N\}$ 最小化：
   $$L_Q(\phi_j) = \mathbb{E}_{(s, a, r, s', d_{\text{term}}) \sim \mathcal{D}_{\text{mix}}}\left[\frac{1}{2}\left(Q_{\phi_j}(s, a) - y\right)^2\right]$$
   Target 网络通过 Polyak 指数滑动平均软更新（典型 $\tau = 0.005$）：
   $$\bar{\phi}_j \leftarrow (1 - \tau)\bar{\phi}_j + \tau \phi_j$$

2. **Actor Policy Loss（最大熵策略改进）**
   固定 Critic 参数，对重参数化动作 $\tilde{a} \sim \pi_\theta(\cdot \mid s)$ 最小化：
   $$L_\pi(\theta) = \mathbb{E}_{s \sim \mathcal{D}_{\text{mix}},\, \tilde{a} \sim \pi_\theta(\cdot \mid s)}\left[\alpha \log \pi_\theta(\tilde{a} \mid s) - \min_{j \in \{1, \dots, N\}} Q_{\phi_j}(s, \tilde{a})\right]$$
   > **实现备注**：部分 RLPD/HIL-SERL 代码库在 Actor 端采用集成均值 $\frac{1}{N}\sum_j Q_{\phi_j}(s, \tilde{a})$ 或子集最小值以平衡保守度与探索速度；在低样本、强接触安全场景下，取 `min` 更保守稳健。

3. **自适应温度 $\alpha$ Loss（Automatic Entropy Tuning）**
   参数化温度 $\alpha = \exp(\log \alpha) > 0$，通过最小化以下目标自动将策略熵 $\mathcal{H}(\pi) = -\mathbb{E}[\log \pi]$ 拉向预设目标熵 $\bar{\mathcal{H}}$：
   $$L_\alpha(\log \alpha) = \mathbb{E}_{s \sim \mathcal{D}_{\text{mix}},\, a \sim \pi_\theta(\cdot \mid s)}\left[-\alpha \left(\operatorname{sg}\left(\log \pi_\theta(a \mid s)\right) + \bar{\mathcal{H}}\right)\right]$$
   - $\operatorname{sg}(\cdot)$ 表示 stop-gradient，避免温度更新干扰策略参数；
   - 默认目标熵常取 $\bar{\mathcal{H}} = -\dim(\mathcal{A})$（精细抓取/装配任务有时适当调低或下调初始 $\alpha$，减少收敛期抖动）。

---

## 3. 仿真到真机（含 LeRobot 仿真复现）关键实操与监控指标

### 3.1 先仿后真：LeRobot 仿真复现推荐路线

直接上真机联调容易将控制链路、图像预处理与算法超参问题耦合在一起。建议按以下四阶段先在仿真（如 LeRobot + Gym / MuJoCo 短时域任务：方块抓取抬起、推块到位、短程插孔）跑通端到端闭环，再迁移真机：

1. **Processor 管线与动作空间对齐**
   - **相机 ROI 与预处理**：统一裁剪任务关键区域（Crop / Resize，如 $128 \times 128$），保证离线示教、分类器训练、在线 Actor 与 Learner 经过 **完全一致** 的预处理 Processor。
   - **动作空间规范**：优先使用相对末端增量控制（Delta EEF pose + 夹爪开关）；严格标定动作缩放系数（action scale）与坐标系朝向，防止仿真/真机方向反向。
   - **离散夹爪处理（可选）**：若采用连续-离散混合夹爪或独立夹爪动作，确保动作归一化区间与硬件限位一致。
2. **离线示教与奖励分类器验证**
   - 采集 20–30 条干净成功示教写入 Prior Buffer，同时采集易混淆的“近似成功但未达标”负样本（hard negatives）。
   - 上线前单独离线评估二元奖励分类器的 **Precision / Recall 与假阳性率（FPR）**；在真机 RL 中，**假阳性（False Positive）远比假阴性致命**，因为策略会迅速学会“卡视角/遮挡镜头”来骗取 $r=1$（Reward Hacking）。
3. **双池采样与异步通信压测**
   - 确认 Learner 启动后 Prior/Online 比例严格符合预期（如 50/50），检查实际吞吐 UTD 与 Actor–Learner 权重同步周期，避免权重长期陈旧导致 off-policy 漂移过大。
4. **人工在环干预规范（HiL Best Practices）**
   - **“短平快”纠偏**：尽量避免整条回合全包接管；仅在策略陷入死锁、即将碰撞或偏离关键接触点时短促介入 1–2 秒，纠回正确状态流形后立刻松手交还给策略，让策略自己学会从临界状态收尾。
   - **复位与初始分布一致**：每次回合复位（reset pose）需与训练设定分布一致；过多随机复位会拉长样本需求，过于固定则降低泛化能力。
   - **安全边界日志化**：记录每次安全护栏触发与人工接管点，高频触发区域往往暴露动作缩放过大或视角遮挡问题。

### 3.2 训练期关键监控指标与异常排查表

| 监控指标 | 健康演进趋势 | 异常信号 | 常见根因与排查手段 |
| :--- | :--- | :--- | :--- |
| **无干预 / 少干预成功率** | 稳步爬升至 >80%–95% | 仅在有人接管时成功，放手即失败 | 过度全包接管导致策略只学到示教后半段；或 `is_intervention` 动作写入错误 |
| **人工干预率（Intervention Rate）** | 随在线步数单调下降 | 居高不下或周期性反弹 | 权重同步延迟过大；学习率偏高导致策略遗忘；工作空间扰动超分布 |
| **Critic Q 值均值与极值** | 平滑收敛在理论界内（二元终止奖励下 $Q \le \frac{1}{1-\gamma}$ 或接近 $\gamma^T$） | 持续飙升、震荡发散或负向坍塌 | 高 UTD 未开 LayerNorm；误将 `terminated` 置 0；集成规模 $N$ 过小；学习率过大 |
| **Critic MSBE Loss ($L_Q$)** | 初期下降后保持平稳低位 | 突然尖峰或阶梯式抬升 | Online Buffer 涌入大量分布外失败轨迹；奖励分类器输出抖动 |
| **策略熵与温度 $\alpha$** | $\alpha$ 自适应调节，熵稳定逼近 $\bar{\mathcal{H}}$ | 熵迅速坍塌（$\alpha \to 0$）或发散（动作剧烈抖动） | 目标熵 $\bar{\mathcal{H}}$ 设得过小/过大；$\log \sigma$ 未裁剪；Jacobian 修正公式写错 |
| **奖励分类器假阳性率（FPR）** | 在线抽检接近 0% | 未完成任务却触发 $r=1$ | 补采策略生成的假阳性负样本加入训练集并重训/微调分类器 |
| **实测 UTD 与同步延迟** | 与设定值基本一致，延迟稳定 | 实测 UTD 远低于目标或同步卡顿 | 图像序列化/IPC 成为瓶颈；建议启用共享内存或异步预取队列 |
