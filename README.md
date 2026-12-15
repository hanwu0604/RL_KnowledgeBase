# RL KnowledgeBase

面向强化学习与机器人算法工程师的专题知识文档与交互式原理工作台。

- **在线知识库门户（GitHub Pages）**：https://hanwu0604.github.io/RL_KnowledgeBase/
- **HIL-SERL 交互式工作台（在线打开）**：https://hanwu0604.github.io/RL_KnowledgeBase/hil-serl/web/hil-serl-workbench.html

---

## 专题目录

| 专题 | 核心知识文档（GitHub 渲染：含 Mermaid + LaTeX） | 交互式单文件网页（在线访问） | 源码路径 |
| :--- | :--- | :--- | :--- |
| **HIL-SERL** | [HIL-SERL 核心笔记](hil-serl/docs/hil-serl-notes.md) | [打开 HIL-SERL 交互工作台](https://hanwu0604.github.io/RL_KnowledgeBase/hil-serl/web/hil-serl-workbench.html) | [`hil-serl/web/hil-serl-workbench.html`](hil-serl/web/hil-serl-workbench.html) |

---

## HIL-SERL 专题概览

1. **[hil-serl/docs/hil-serl-notes.md](hil-serl/docs/hil-serl-notes.md)**
   - 异步 Actor–Learner 闭环架构（Mermaid 流程图）、Prior / Online 双池 50/50 对称采样、视觉二元奖励分类器与 `terminated` / `truncated` 边界区分；
   - SAC / RLPD 数学底座：Squashed Gaussian Actor（重参数化 + $\tanh$ Jacobian 修正）、多 Critic 集成（LayerNorm + 子集取最小 + Polyak 软更新）、软 TD-Target 与三大 Loss（$L_Q$、$L_\pi$、$L_\alpha$）；
   - LeRobot 仿真复现四阶段路线与训练期 7 项核心监控排查表。
2. **[hil-serl/web/hil-serl-workbench.html](https://hanwu0604.github.io/RL_KnowledgeBase/hil-serl/web/hil-serl-workbench.html)**
   - 零外部依赖单文件交互式网页，可在线浏览也可离线双击本地打开；
   - 支持点击式四模块闭环解析、公式速查卡、5 组快捷场景预设、9 项参数实时滑块调节、软 TD-Target 分量拆解可视化与实时工程诊断提示。

---

## 目录结构

```text
RL_KnowledgeBase/
├── README.md                              # 仓库文档总览
├── index.html                             # GitHub Pages 知识库门户首页
├── .nojekyll                              # 禁用 Jekyll，直出静态页面
└── hil-serl/
    ├── docs/
    │   └── hil-serl-notes.md              # HIL-SERL 核心工程笔记
    └── web/
        └── hil-serl-workbench.html        # HIL-SERL 交互式单文件工作台
```
