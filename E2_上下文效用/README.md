# E2 — 上下文效用实验（最终版）

**目的**：检验"历史上下文对任务质量的贡献是否随位置系统性变化"，并比较何种衰减函数最优（对应论文 RQ1 / RQ2）。

**模型**：deepseek-flash（主体/代码）、qwen-turbo（Agent）
**日期**：2026-09-14（最终版）
**成本**：全程约 ¥80（含所有迭代；最终主实验 ¥35 + 窗口 ¥8 + Agent ¥0.4）

---

## 目录结构

```
E2/
├── README.md                    ← 本文件
├── 01_paper/                    ← 论文部分
│   ├── paper_section.tex        ← ★ 英文正式版（LaTeX，可直接 \input，已验证编译）
│   ├── paper_section.md         ← 中文版
│   ├── paper_section_preview.pdf
│   └── figures/                 ← 3 张图（条件对比/位置效应/衰减模型）
├── 02_results/                  ← 最终数据与汇总
│   ├── E2_最终汇总.md           ← ★ 最终汇总报告（先看这个）
│   ├── main_cuad_code.csv       ← 主数据（5,110 次调用，CUAD+代码）
│   ├── main_promptcache.csv     ← 原始 API 记录
│   ├── agent_raw.csv            ← Agent 数据（600 次运行）
│   └── window_policy.csv        ← 窗口管理数据（830 观测）
├── 03_code/                     ← 实验代码
│   ├── datasets.py              ← 数据集加载（CUAD/BigCodeBench/Agent）
│   ├── runner.py                ← 主运行器（6条件×窗口策略，含缓存优化）
│   ├── agent_env.py / agent_runner.py ← Agent 工具循环
│   ├── code_exec.py             ← 代码单测评分（沙箱执行）
│   ├── analyze_final.py         ← 分析（5模型+聚类CI）
│   ├── preflight.py             ← 前提预检（位移/跨度/条件互异）
│   └── exploratory/             ← 探索期脚本（历史，供参考）
├── 04_deliverables/             ← 清单要求的交付物
│   ├── prompt_templates.md      ← 提示词模板
│   ├── score.py / build_references.py / references.csv ← 评分工具
│   └── datasets.md              ← 数据集许可证与选择规则
├── data/                        ← 原始数据集（CUAD、BigCodeBench、HumanEval、RepoBench 等）
└── _archive/                    ← 废弃的中间版本（早期有缺陷的数据，不要引用）
```

---

## 核心结果（一句话版）

在 100 份 CUAD 法律合同（最长 62K tokens）上：

1. **内容贡献大**：移除答案内容 → 质量跌 0.20–0.22
2. **位置效应显著但非单调**（near−far = −0.045, p<0.05）：**中部最差**——"lost in the middle"，与"越远越差"**方向相反**
3. **无距离衰减族胜出**：仅相关性基准（RMSE 0.303）优于所有衰减模型
4. **Agent**：每段早期观察不可替代（full 100/100 → 删任一 ≈ 0）

**结论**：定价权重 $w$ 应锚定内容相关性，而非顺序距离。

---

## 图表口径（复现时必读）

- **图 1（条件对比）**：`main_cuad_code.csv` 中 CUAD longdoc 各 `condition` 的质量均值（n=100/条件）。
- **图 2（位置效应）**：三根柱**就是** `move_far`（=把目标块放到**最前**，0.642）、`full`（目标块停留在**自然位置**，0.584）、`move_near`（=放到**最后**，0.598）三个条件的均值，轴标签写作"开头 / 中部 / 末尾"。
  依据：`full` 下目标块的相对位置均值 **0.485**、中位 0.477，**100 份里 95 份落在中部区间**，故标为"中部"成立。
- **图 3（衰减族）**：测试集 RMSE，来自 `03_code/analyze_final.py` 的样本外比较（relevance-only 0.303、piecewise 0.311、power 0.391、hyperbolic 0.415、exponential 0.431）。
- ⚠️ **本目录不含画图脚本**，三张 PNG 由当时的分析过程直接产出。若要复现图像，按上面的口径从 CSV 重画即可（数值均与 CSV 一致）。

---

## 重要说明

- **本次实验经历多轮修复才得出可信结论**：先后修掉 10+ 个设计缺陷（near/far 无位移、答案重复、评分截断、分析不区分目标块、summary 抄答案等）。`_archive/` 里的数据均基于有缺陷的设计，**不得引用**。
- **预检是本项目标准流程**：`03_code/preflight.py` 在每次实验前验证位移有效性和距离跨度。
- **成本优化**：主实验用降序删除 + 前缀缓存，命中率 56%，成本从 ¥68 降到 ¥35。

## 复现

```bash
export E2_API_KEY=sk-...       # DeepSeek 官方 key
cd 03_code
python3 preflight.py --per-type 30          # 预检（必须全过）
python3 runner.py --per-type 100 \
  --conditions full,remove,move_near,move_far,summary,distractor \
  --window-policies hard --workers 10 --outdir ../02_results --outfile main_cuad_code.csv
python3 analyze_final.py --input ../02_results/main_cuad_code.csv
```
