# RL KnowledgeBase

面向强化学习与机器人算法工程师的专题知识文档与交互式原理工作台。

- **HIL-SERL 交互式工作台（GitHub Pages）**：https://hanwu0604.github.io/RL_KnowledgeBase/hil-serl/web/hil-serl-workbench.html（根网址直达：https://hanwu0604.github.io/RL_KnowledgeBase/）
- **MBRL & SuperMimic 交互式工作台（GitHub Pages）**：https://hanwu0604.github.io/RL_KnowledgeBase/mbrl-supermimic/web/mbrl-supermimic-workbench.html
- **SuperMimic 科研细节工作台（Critic 消融与推力回稳沙盒）**：https://hanwu0604.github.io/RL_KnowledgeBase/mbrl-supermimic/web/supermimic-details-workbench.html

---

## 专题目录

| 专题 | 核心知识文档（GitHub 渲染：含公式与架构图） | 交互式单文件网页（在线访问） | 源码路径 |
| :--- | :--- | :--- | :--- |
| **HIL-SERL** | [HIL-SERL 核心笔记](hil-serl/docs/hil-serl-notes.md) | [打开 HIL-SERL 交互工作台](https://hanwu0604.github.io/RL_KnowledgeBase/hil-serl/web/hil-serl-workbench.html) | [`hil-serl/web/hil-serl-workbench.html`](hil-serl/web/hil-serl-workbench.html) |
| **MBRL & SuperMimic** | [MBRL 演进与 SuperMimic 深度解析](mbrl-supermimic/docs/mbrl-supermimic-notes.md) | [MBRL & SuperMimic 工作台](https://hanwu0604.github.io/RL_KnowledgeBase/mbrl-supermimic/web/mbrl-supermimic-workbench.html) / [SuperMimic 科研细节工作台](https://hanwu0604.github.io/RL_KnowledgeBase/mbrl-supermimic/web/supermimic-details-workbench.html) | [`mbrl-supermimic/web/mbrl-supermimic-workbench.html`](mbrl-supermimic/web/mbrl-supermimic-workbench.html)<br>[`mbrl-supermimic/web/supermimic-details-workbench.html`](mbrl-supermimic/web/supermimic-details-workbench.html) |

---

## 专题概览

### 1. HIL-SERL（Human-in-the-Loop Sample-Efficient RL）
- **文档**：[hil-serl/docs/hil-serl-notes.md](hil-serl/docs/hil-serl-notes.md) — 异步 Actor–Learner 闭环架构、Prior / Online 双池 50/50 对称采样、二元奖励分类器与 `terminated` / `truncated` 边界区分、SAC / RLPD 数学底座与 LeRobot 仿真复现排查清单。
- **网页**：[hil-serl/web/hil-serl-workbench.html](https://hanwu0604.github.io/RL_KnowledgeBase/hil-serl/web/hil-serl-workbench.html) — 全链路交互架构与梯度计算图、节点检视器、TD-Target 与三大 Loss 实时数值沙盒、网络梯度对照表与排障诊断卡。

### 2. MBRL & SuperMimic（CoRL 2026 Oral · Humanoid Whole-Body Control）
- **文档**：[mbrl-supermimic/docs/mbrl-supermimic-notes.md](mbrl-supermimic/docs/mbrl-supermimic-notes.md) — MBRL 演进脉络与四大工程痛点、三方在线交替训练闭环（采数 / $k$ 步世界模型拟合 / 冻结 $\omega$ 的 $H$ 步 BPTT + Critic 兜底）、策略优化目标 $\hat{J}(\theta)$ 与软生存权重 $c_t$、PPO vs SAC/RLPD vs SuperMimic 对比矩阵与两阶段复现路线。
- **网页 1（全景演进工作台）**：[mbrl-supermimic/web/mbrl-supermimic-workbench.html](https://hanwu0604.github.io/RL_KnowledgeBase/mbrl-supermimic/web/mbrl-supermimic-workbench.html) — MBRL 演进路线切换、三方闭环与 BPTT 反向梯度流交互图、节点检视器、BPTT 展开步长/折扣/误差/推力扰动与 Critic 消融实时模拟器及可复制 Markdown 笔记。
- **网页 2（科研细节工作台）**：[mbrl-supermimic/web/supermimic-details-workbench.html](https://hanwu0604.github.io/RL_KnowledgeBase/mbrl-supermimic/web/supermimic-details-workbench.html) — 三阶段冻结/解冻边界、模块输入输出契约（$E_\theta + D_\theta$ / $f_\omega$ / 无 EMA Target 的 $V_\psi$）、H-Step 展开与外部推力扰动下 With Critic vs. No Critic 双 Canvas 实时对比沙盒。

---

## 目录结构

```text
RL_KnowledgeBase/
├── README.md                                          # 仓库文档总览
├── index.html                                         # GitHub Pages 首页（当前直达 HIL-SERL 工作台）
├── .nojekyll                                          # 禁用 Jekyll，直出静态页面
├── hil-serl/
│   ├── docs/
│   │   └── hil-serl-notes.md                          # HIL-SERL 核心工程笔记
│   └── web/
│       └── hil-serl-workbench.html                    # HIL-SERL 全链路交互工作台
└── mbrl-supermimic/
    ├── docs/
    │   └── mbrl-supermimic-notes.md                   # MBRL & SuperMimic 深度解析笔记
    └── web/
        ├── mbrl-supermimic-workbench.html             # MBRL & SuperMimic 全景学习工作台
        └── supermimic-details-workbench.html          # SuperMimic 科研细节与 Critic 消融沙盒
```
