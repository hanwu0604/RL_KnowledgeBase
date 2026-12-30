# DRAM: Delta-rule Recurrent Associative Memory for Robot Manipulation Policies

- **arXiv ID**: `2609.32453`
- **原文链接**: [Abstract 摘要页](https://arxiv.org/abs/2609.32453) | [HTML 全文](https://arxiv.org/html/2609.32453v1)
- **在线交互式工作台**: [DRAM 论文精读与交互实验室（GitHub Pages）](https://hanwu0604.github.io/RL_KnowledgeBase/dram/web/dram-workbench.html)（源码：[dram-workbench.html](../web/dram-workbench.html)）
- **核心标签**: `冻结骨干 Frozen Backbone` `O(1) 固定容量` `Read–Fuse–Write` `帧同步联合写入`

---

## 一、核心定位与设计哲学

- **解决痛点**：现有预训练机器人策略骨干（VLA / DiT）通常仅依赖当前帧或极短历史窗口，在长时序依赖与部分可观测（POMDP，如物体被遮挡、需要记住前序子任务状态）任务上表现脆弱；而直接解冻 VLM 做长序列微调既昂贵又极易破坏预训练表征。DRAM 在保持预训练视觉编码器与 VLM 骨干**完全冻结**的前提下，外挂一个**固定容量 $O(1)$ 的后置记忆模块**，解决长程时序记忆问题。
- **第 1 帧初始化与严格执行顺序**：每个回合（Episode）开始时，记忆状态重置为全零矩阵 $S_0^{(h)} = \mathbf{0} \in \mathbb{R}^{d_k \times d_v}$。每一帧严格按 **READ $\to$ FUSE $\to$ WRITE** 的数据依赖顺序执行：第 1 帧读出全零历史，输出保持当前观测 $X_1^Q$，随后再将 $(K_1, V_1)$ 写入 $S_1$ 供第 2 帧读取，从机制上杜绝“当前帧读到自己”。

```mermaid
flowchart LR
    OBS["冻结骨干帧级特征\nX_t = {X_t^Q, X_t^K, X_t^V}"] --> LN["LayerNorm + 线性投影\n行 l2 归一化 Q_t, K_t"]
    PREV["上一帧记忆 S_{t-1}\n(第 1 帧重置为 0)"] --> READ["1. READ 检索\nR_t^(h) = Q_t^(h) S_{t-1}^(h) / sqrt(d_k)"]
    LN -->|"Q_t"| READ
    READ -->|"多头拼接 R_t"| FUSE["2. FUSE 零初始化门控残差\nY_t = X_t^Q + f_O(sigma(f_G(X_t^Q)) ⊙ R_t)"]
    OBS -->|"X_t^Q"| FUSE
    FUSE --> HEAD["输出流 Y_t -> 动作专家 / 策略头"]
    LN -->|"K_t, V_t"| WRITE["3. WRITE 帧同步联合写入\nA Delta = K_t^T W_t (V_t - K_t S_bar)"]
    PREV -->|"软衰减 S_bar = gamma_t S_{t-1}"| WRITE
    WRITE --> NEXT["新记忆状态 S_t = S_bar + Delta\n传给第 t+1 帧 (O(1) 恒定尺寸)"]
```

---

## 二、Section 3.1 框架概览（Framework Overview）

在控制步 $t$，冻结的 VLM / 视觉骨干编码当前帧观测，输出帧级潜空间 token 序列 $X_t = \{X_t^Q, X_t^K, X_t^V\}$，保留帧级序列粒度而非池化为单向量：

$$X_t^Q \in \mathbb{R}^{M \times D_Q}, \qquad X_t^K \in \mathbb{R}^{N \times D_K}, \qquad X_t^V \in \mathbb{R}^{N \times D_V} \tag{5}$$

经过 LayerNorm 归一化 $Z_t^{\{\cdot\}} = \mathrm{LN}(X_t^{\{\cdot\}})$ 后，分别线性投影至自定义记忆空间，并对 $Q, K$ 做按行 $\ell_2$ 归一化（确保键向量单位范数）：

$$Q_t^{(h)} = \mathrm{Norm}\big(Z_t^Q W_Q^{(h)}\big), \qquad K_t^{(h)} = \mathrm{Norm}\big(Z_t^K W_K^{(h)}\big), \qquad V_t^{(h)} = Z_t^V W_V^{(h)} \tag{6}$$

每层由 $H$ 个独立联想记忆状态承载历史，尺寸与回合长度无关：

$$\mathcal{S}_t = \big\{S_t^{(h)} \in \mathbb{R}^{d_k \times d_v} \mid h = 1, \dots, H\big\} \tag{7}$$

核心执行三个基本原语：

$$\begin{aligned}
\mathrm{READ}: R_t &= \mathrm{Read}(Q_t, S_{t-1}) \\
\mathrm{FUSE}: Y_t &= \mathrm{Fuse}(X_t^Q, R_t) \\
\mathrm{WRITE}: S_t &= \mathrm{Write}(K_t, V_t, S_{t-1}, \gamma_t, \beta_t)
\end{aligned} \tag{8–10}$$

### 两种宿主接入接口对比

| 接口模式 | 典型宿主 | 序列长度关系 | 接入方式 |
| :--- | :--- | :---: | :--- |
| **共享源（Shared-source）** | DiT 宿主 | $M = N$ | $X_t^Q, X_t^K, X_t^V$ 取自同一骨干序列；`FUSE` 返回融合序列 $Y_t$ 直接替代原序列向后堆叠，动作头无需修改。 |
| **分离源（Separate-source）** | $\pi_{0.5}$ 宿主 | $M \neq N$ | 从骨干潜表征提取写入源 $X_t^K, X_t^V$，搭配独立查询槽 $X_t^Q$；读出结果作为额外上下文，与未改动宿主 token 流并行输入策略。 |

### 三大维度守恒规律
1. **记忆尺寸恒定 $O(1)$**：无论回合多长，记忆矩阵 $S_t$ 永远锁死为 $(H, d_k, d_v)$。
2. **输出流无缝还原**：经 `FUSE` 投影 $f_O$ 后，$Y_t$ 精确还原为 $(M, D_Q)$，无侵入对接下游动作头。
3. **求解方阵与 $N$ 无关**：对称正定矩阵 $A$ 仅为 $(d_k, d_k)$，不随视觉 patch 数 $N$ 膨胀。

---

## 三、Section 3.2 READ 与 FUSE（记忆访问与历史融合）

- **READ（帧级检索）**：在任何写入之前，用当前帧查询 $Q_t$ 从更新前状态 $S_{t-1}$ 并行检索历史，并沿特征维拼接多头输出：

$$R_t^{(h)} = \frac{Q_t^{(h)} S_{t-1}^{(h)}}{\sqrt{d_k}} \in \mathbb{R}^{M \times d_v}, \qquad R_t = \Big\|_{h=1}^{H} R_t^{(h)} \in \mathbb{R}^{M \times H d_v} \tag{11}$$

- **FUSE（零初始化门控残差）**：通过门控残差分支将历史读出 $R_t$ 融回查询流：

$$Y_t = \mathrm{Fuse}(X_t^Q, R_t) = X_t^Q + f_O\big(\sigma(f_G(X_t^Q)) \odot R_t\big) \tag{12}$$

  - $f_G: \mathbb{R}^{D_Q} \to \mathbb{R}^{H d_v}$ 为普通带偏置线性层 `nn.Linear(D_Q, H * d_v)`，配合 $\sigma(\cdot)$ 充当 $(0,1)$ 通道阀门；
  - $f_O: \mathbb{R}^{H d_v} \to \mathbb{R}^{D_Q}$ 为输出投影线性层 `nn.Linear(H * d_v, D_Q)`，采用**全零初始化**，使 `FUSE` 在第 0 步为精确恒等映射 $Y_t = X_t^Q$，接入冻结大模型时不破坏原有特征分布。

```python
# PyTorch 伪代码：零初始化门控残差 FUSE（对应公式 12）
f_G = nn.Linear(D_Q, H * d_v, bias=True)
f_O = nn.Linear(H * d_v, D_Q, bias=True)

# 关键一步：f_O 全零初始化，确保第 0 步为精确恒等映射
nn.init.zeros_(f_O.weight)
nn.init.zeros_(f_O.bias)

gate = torch.sigmoid(f_G(X_Q))   # Shape: (M, H * d_v), 范围 (0, 1)
Y = X_Q + f_O(gate * R)          # Shape: (M, D_Q), 无缝还原骨干维度
```

---

## 四、Section 3.3 帧同步联合写入（Frame-Synchronous Joint Write）

1. **帧级保留门控与 token 级写入权重**：

$$\gamma_t^{(h)} = \exp\big\{-\exp(a_h)\,\zeta(\bar{g}_t u_{\gamma, h} + b_{\gamma, h})\big\} \in (0, 1), \qquad \bar{S}_{t-1}^{(h)} = \gamma_t^{(h)} S_{t-1}^{(h)} \tag{13}$$

$$\beta_{t,i}^{(h)} = \sigma(g_{t,i} u_{\beta, h} + b_{\beta, h}), \qquad \hat{\beta}_{t,i}^{(h)} = \min(\beta_{t,i}^{(h)}, 0.99), \qquad w_{t,i}^{(h)} = p_i \frac{\hat{\beta}_{t,i}^{(h)}}{1 - \hat{\beta}_{t,i}^{(h)}} \le 99 \tag{14}$$

2. **“守旧 vs 记新”联合优化目标**：

$$S_t = \arg\min_{S \in \mathbb{R}^{d_k \times d_v}} \underbrace{\frac{1}{2}\|S - \bar{S}\|_F^2}_{\text{守旧锚定项}} + \underbrace{\frac{1}{2}\|W_t^{1/2}(K_t S - V_t)\|_F^2}_{\text{记新拟合项}} \tag{15}$$

3. **闭式解与实际线性求解**：对公式 (15) 求导得对称正定矩阵 $A \triangleq I_{d_k} + K_t^\top W_t K_t$，闭式解为：

$$S_t = A^{-1}\bar{S} + A^{-1} K_t^\top W_t V_t \tag{16}$$

工程实现中不显式求逆 $A^{-1}$，而是令 $S_t = \bar{S} + \Delta$，通过 Cholesky 等求解器直接解增量方程：

$$A \Delta = K_t^\top W_t (V_t - K_t \bar{S}) \tag{17}$$

- **为何不做顺序逐 token 写入**：同一帧的视觉 token 同时到达，空间排列无时间先后含义。若沿用文本 Delta-rule 逐 token 迭代 $N$ 次，每次更新都会改变后续 token 的预测基准，引发依赖任意扫描顺序的近因偏差（recency bias）；帧同步联合写入则将整帧视为单次同时观测。
- **三条数学性质**：
  - **(i) 单 token 对应性**：单条单位范数关联 $(k, v)$ 且 $w = \hat{\beta}/(1-\hat{\beta})$ 时，严格退化为门控 Delta-rule；
  - **(ii) 帧内置换不变性**：对 $K_t, V_t$ 的行与 $W_t$ 对角元素做相同置换，$S_t$ 保持完全不变；
  - **(iii) 有界证据累积**：同一关联重复 $n$ 次，等效写入强度为 $\frac{nw}{1+nw} < 1$，单调强化且有界饱和（覆盖方向旧记忆残留 $\frac{\gamma_t}{1+nw}$，未覆盖方向旧记忆保留 $\gamma_t$）。

---

## 五、Section 3.4 训练与部署（TBPTT 与两层优化目标）

- **两层优化目标解耦**：
  - **内层（单帧前向算子）**：公式 (15) / (17) 并非训练 Loss，而是确定的记忆更新规则，**训练与推理部署时每一帧都要执行**，一步线性求解无需迭代梯度下降；
  - **外层（网络训练目标）**：无任何记忆重构辅助损失，仅用下游动作预测 Flow Matching 损失 $\mathcal{L}_{\mathrm{FM}}$ 监督，梯度穿过 TBPTT 窗口与可微求解器自动塑造记忆内容：

$$\mathbf{a}_t^\tau = (1 - \tau)\mathbf{a}_t + \tau\epsilon, \qquad u_t = \epsilon - \mathbf{a}_t, \qquad \mathcal{L}_{\mathrm{FM}} = \mathbb{E}\big\|v_{\theta,\psi}(\mathbf{a}_t^\tau, \tau, c_t, R_t) - u_t\big\|_2^2 \tag{18}$$

| 对比维度 | 训练阶段（Training） | 推理部署阶段（Deployment） |
| :--- | :--- | :--- |
| **公式 (17) 线性求解** | **需要**（TBPTT 窗口内每帧前向求解） | **需要**（每来一帧观测触发一次读—写更新） |
| **反向传播与冻结范围** | 冻结视觉编码器与 VLM；仅在窗口边界 detach 记忆状态 | 纯前向推理，所有网络权重固定 |
| **与 Action Chunk 配合** | 窗口内连续展开多帧，有效帧损失跨 rank 取平均 | 每帧更新记忆，动作专家按需去噪；跨块保持、跨回合清零 |
| **显存与计算开销** | 激活显存随 TBPTT 窗口长度线性增长 | 显存与单步计算均为**常数 $O(1)$** |

---

## 六、实验表现与技术栈定位

### 真机实验（Table 4）与 LIBERO 稳健性
- **Insertion（插入子任务）**：DiT 无记忆基线 `90.0%` $\to$ DiT + DRAM **`100.0%`**（`+10.0%`）
- **Full Task（长程完整任务）**：DiT 无记忆基线 `0.0%` $\to$ DiT + DRAM **`85.0%`**（`+85.0%` 质变）
- **LIBERO-Goal**：稳住 **`98.00%`** 不掉点

### 技术栈正交互补定位
- **CANDO（空间 / 动力学残差 RL）**：与 DRAM 共享“冻结预训练底模 + 外挂轻量模块”哲学；CANDO 用门控噪声 + 动作双空间残差突破真机灵巧手控制上限，DRAM 补齐时间维度记忆短板。
- **TwinRL（3DGS 虚实协同 RL）**：通过 3DGS 运动学数字孪生预热 Critic 并定向点名真机 HiL 纠偏，解决 OOD 空间探索效率问题，与 DRAM 的长时序状态追踪正交互补。
- **LaST-R1（潜空间物理推理）**：在动作执行前引入自适应物理潜空间 CoT 推理（LAPO），强化前瞻性物理动力学推演；DRAM 则负责回顾性历史状态记忆。
