# E4 — 跨 API 冷缓存切换实验（最终版）

**目的**：验证用户从已有暖缓存的厂商 A 切到厂商 B 时，费用/延迟增加多少，以及"可携带折扣"能减少多少切换摩擦（对应《实验执行清单》§六、论文 RQ3 / §9.5）。

**厂商**：A = DeepSeek 官方 `deepseek-flash`（在位者）｜B = 阿里云百炼 `qwen3.8-flash`（迁入方）
**日期**：2026-09-16/17｜**花费**：¥20.71｜**规模**：**10K / 100K / 200K 三长度 × 20 轮 = 360 次有效测量**

---

## 目录结构

```
E4/
├── README.md                  ← 本文件
├── E4_最终汇总.md             ← ★ 最终汇总报告（先看这个）
├── E4_对照清单.md             ← 清单 §六 逐条打勾
├── 01_paper/                  ← 论文段落
│   ├── e4_section.tex         ← 英文正式版（LaTeX，已验证编译）
│   └── e4_section.md          ← 中文版
├── code/
│   ├── e4_switch.py           ← 采集脚本（真冷启动 + TTFT + 断点续跑 + 并行）
│   ├── e4_merge_analyze.py    ← 合并多 worker 结果、统一价格基准、出分析
│   └── sim_switching_vs_length.py ← 模拟切换溢价 vs 长度（对照论文 §9.5）
└── results/
    ├── e4_switching_raw_MERGED.csv   ← ★ 主数据（360 条，成本已统一到高峰基准）
    ├── e4_switching_summary.json     ← 机器可读汇总
    ├── e4_raw_usage*.jsonl           ← 每次调用的原始 usage
    ├── e4_price_sources.md           ← 价格与缓存机制来源
    └── sim_vs_measured_200k.md       ← 模拟 vs 实测对照（含 100K）
```

---

## 核心结果（一句话版）

- **冷切换溢价**：10K **1225%**、100K **2412%**、200K **2529%**，随长度单调上升（因在位方暖档有块固定底）。
- **100K 与论文 §9.5 同长度**：模拟给 426%，实测 **2412%**（差约 6 倍，因真实缓存折扣 2% 远深于假设的 10%）。
- **可携带折扣节省 67.6%→4.4%**（r=0.70→0.99），与论文 §9.5 模拟区间逐点吻合。
- **混淆项**：同一文本在 Qwen 分词器下多 1.34–1.40× token；延迟由厂商基线主导（Qwen 200K 首 token 70.6s vs DeepSeek 4.0s）。

## 两个重要工程点

1. **制造真冷启动**：必须把随机标记**均匀嵌入**文本每一句。只在开头加 nonce 无效——两家都按 1024-token 块匹配前缀，会命中更深处的重复内容。实测此法下 60/60 冷调用 `cached=0`。
2. **价格基准必须统一**：DeepSeek 有高峰/空闲两档（空闲半价）。10K/200K 在高峰采集、100K 在空闲采集，若不统一会把 100K 溢价虚高到 4919%。`e4_merge_analyze.py` 已把全部金额重算到**高峰基准**（`E4_COST_BASIS` 可切换）。

## 复现

```bash
export E4_A_URL=https://api.deepseek.com            E4_A_KEY=...  E4_A_MODEL=deepseek-flash
export E4_B_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
export E4_B_KEY=...  E4_B_MODEL=qwen3.8-flash

cd code
python3 e4_switch.py --lengths 10000 100000 200000 --repeats 20 --yes --outdir ../results
python3 e4_merge_analyze.py      # 合并 + 统一价格基准 + 分析
```

> 长跑建议：`--max-seconds` 分段 + 断点续跑（只认完整轮次）；多长度可用 `--tag` 起并行 worker 后合并。
