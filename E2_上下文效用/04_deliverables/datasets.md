# E2 数据集说明（名称、来源、许可证、样本选择规则）

对应清单交付物：**数据集名称、许可证和样本选择规则**。

---

## 一、数据集总览

| 数据集 | 用途 | 来源 | 许可证 | 状态 |
|---|---|---|---|---|
| HotpotQA | 长文档 QA | HuggingFace `hotpotqa/hotpot_qa` | **CC BY-SA 4.0** ✅ | 已核实 |
| Qasper | 长文档 QA（学术论文） | HuggingFace `allenai/qasper` | **CC BY 4.0** ✅ | 已核实 |
| 2WikiMultihopQA | 长文档 QA | 经 LongBench 分发 | **待核实** ⚠️ | 见下 |
| MuSiQue | 长文档 QA | 经 LongBench 分发 | **待核实** ⚠️ | 见下 |
| RepoBench-P | 代码仓库 QA | 经 LongBench 分发 | **待核实** ⚠️ | 见下 |
| InfiniteBench (kv_retrieval) | 长上下文（探索版用） | HuggingFace `xinrongzhang2022/InfiniteBench` | **待核实** ⚠️ | 见下 |
| 合成 Agent 转录 | 多轮 Agent | 本实验生成 | 无（自建） | — |

> ⚠️ **待核实**项：经查询，LongBench（THUDM/LongBench）、InfiniteBench、RepoBench 三个代码库**未找到明确的 LICENSE 文件**，HF 数据集页也无 license 标签。**投稿前必须逐一核实**（检查各 GitHub 仓库根目录的 LICENSE，或联系作者）。**本文件不臆断许可证。**

---

## 二、各数据集详情

### 1. HotpotQA
- **来源**：https://huggingface.co/datasets/hotpotqa/hotpot_qa
- **许可证**：CC BY-SA 4.0（HF 元数据确认）
- **任务**：多跳问答，context 由 `Passage 1: …` 到 `Passage N:` 的段落组成
- **本实验用法**：作为长文档 QA 任务；每个任务的目标块是含答案的那一段

### 2. Qasper
- **来源**：https://huggingface.co/datasets/allenai/qasper
- **许可证**：CC BY 4.0（HF 元数据确认）
- **任务**：学术论文问答
- **本实验用法**：同上

### 3. 2WikiMultihopQA / MuSiQue
- **来源**：经 LongBench（https://github.com/THUDM/LongBench）分发
- **许可证**：**待核实**（见上）
- **任务**：多跳问答，结构与 HotpotQA 相同（`Passage N:` 分块）
- **本实验用法**：同上

### 4. RepoBench-P
- **来源**：经 LongBench 分发（原始仓库 https://github.com/RepoBench/RepoBench ）
- **许可证**：**待核实**（见上）
- **任务**：跨文件代码补全；context 是多个真实仓库文件（按路径分隔）
- **本实验用法**：**不是**用原始补全任务，而是保留真实仓库文件作为上下文块，在目标文件中注入一个可定位的标记函数 `get_marker_XXXXXX()`，问它的返回值。见下方"样本选择规则"。

### 5. InfiniteBench (kv_retrieval)
- **来源**：https://huggingface.co/datasets/xinrongzhang2022/InfiniteBench
- **许可证**：**待核实**（见上）
- **任务**：长上下文键值对检索（约 2500 个 UUID 键值对，问某键的值）
- **本实验用法**：**探索版**用于长上下文距离衰减（单针/多针）；**严格版未使用**

### 6. 合成多轮 Agent 转录
- **来源**：本实验生成（`code/datasets.py` 的 `load_agent`）
- **许可证**：无版权问题（自建）
- **构造**：12 轮的对话转录，早期轮次中陈述一条硬约束（如 "never call the production database directly"），其余为填充轮次

---

## 三、样本选择规则（可复现）

以下规则全部实现在 `code/datasets.py` 中，种子固定为 **20260913**。

### 长文档 QA
1. 对每个数据集先 `random.shuffle`（种子 20260913）；
2. **只保留答案唯一出现于某一段**的条目（`len(hits) == 1`）——这保证目标块定义明确、可做删块；
3. 每个数据集最多取前 N 条（N = per-type，严格版取 100）；
4. 长文档合计上限 = `per_type`（严格版各取一部分，总 100 个）；
5. 段落切分：按正则 `Passage \d+:` 分割。

### 代码仓库 QA
1. 对 RepoBench-P 先 `random.shuffle`（种子 20260913）；
2. 按路径行正则切分为多个文件块，**至少 3 个文件**才保留；
3. 随机选一个文件作目标，注入标记函数 `get_marker_GET_XXXXXX()`，返回值是随机 9 位数字；
4. 每任务用固定的 `random`（种子 + 索引）生成标记名和返回值，**可复现**；
5. 每类上限 = `per_type`。

### 多轮 Agent
1. 合成 12 轮转录；
2. 目标轮随机选在**前 3 轮**（`randint(0, 2)`）；
3. 约束从 6 条预设中循环选取；
4. 任务数 = `per_type`。

### 严格版总量
```
长文档 100 + 代码 100 + Agent 100 = 300 个任务
每任务 6 条件 × 5 窗口策略 = 30 个数据单元
合计 300 × 30 = 9,000 个数据单元
```

---

## 四、参考标准答案

结果 CSV 只存了模型回答（`answer`），未存参考答案。参考答案可由以下命令**确定性重建**：

```bash
python3 deliverables/build_references.py --out references.csv
```

已生成的参考答案表：`deliverables/references.csv`（300 行，含 task_id / task_type / dataset / reference）。
经验证，用该表重算的分数与存储分数**完全一致**（0 处不符）。

---

## 五、投稿前必办

1. **逐一核实**上表标注"待核实"的数据集许可证——检查各 GitHub 仓库的 LICENSE 文件；
2. 若某数据集无明确许可证，在论文中说明使用范围，或改用有明确许可证的同类数据；
3. 合成 Agent 数据在论文中须**明确标注为合成**，不得表述为真实用户数据。
