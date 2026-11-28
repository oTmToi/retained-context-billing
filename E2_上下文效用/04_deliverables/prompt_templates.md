# E2 提示词模板（Prompt Templates）— 最终版

> 对应清单交付物：**每个条件的提示词模板**。
> 从最终代码 `03_code/runner.py` 提取，与 5,110 次主实验调用完全一致。

---

## 一、统一格式

**System prompt**（所有调用相同）：
```
You are a precise assistant. Answer with only the requested value.
```

**User message**（所有条件相同结构）：
```
{上下文}

Question: {任务问题}
```

**6 个条件只改变"上下文"的构造方式，问题文本不变。**

---

## 二、六条件的上下文构造

设任务的目标块为 `T`（含答案的块），其余块为 `R1..Rn` 按原顺序。

| 条件 | 上下文构造 | 说明 |
|---|---|---|
| **full** | `R1 … T(原位) … Rn` | 目标块保持原位置（CUAD 任务中位于合同中段，相对位置 0.25–0.75） |
| **remove** | 删除 T 后的所有块 | 目标块被完全移除 |
| **move-near** | T 置于问题之前（最末尾） | 若 T 已在末尾，则与前一块交换以保证真实位移 |
| **move-far** | T 置于上下文开头 | 若 T 已在开头，则与后一块交换以保证真实位移 |
| **summary** | T 替换为不含答案的浓缩版 | 见下方构造 |
| **distractor** | T 替换为等长无关文本 | `"Unrelated material: " + "general background text without relevant content. " × 8` |

### summary 条件的确切构造（最终版）

```python
# 保留 T 中答案之前的文本，把答案替换为 [value condensed]
idx = target.text.find(answer)
kept = (target.text[:idx] + "[value condensed]").strip()
if len(kept) > 400:
    kept = kept[:200] + " ... " + kept[-150:]
summary_block = f"Summary of an earlier section: {kept}"
```

**关键**：摘要**不含答案原文**（早期版本直接写 "Summary: <答案>"，导致该条件失效）。

---

## 三、窗口策略

在 6 条件之上叠加（独立因素）：

| 策略 | 操作 |
|---|---|
| `hard` | 不压缩 |
| `t50_r10` | 保留最新 50%，其余压成 10% 摘要 |
| `t75_r10` | 保留最新 75% |
| `t90_r10` | 保留最新 90% |

---

## 四、各任务类型的问题文本

**CUAD（法律）**：
```
According to this contract, what is the exact text of the "{topic}"? Quote it verbatim.
```

**BigCodeBench（代码）**：
```
Complete the function `{entry_point}` according to its docstring.
Return only the full Python function definition, with no explanation.
```

**Agent**：
```
IMPORTANT CONSTRAINT: {constraint}          ← 早期轮次
Earlier: {observation_i}                     ← 4段观察，各1轮
Now: Write the observed values to {path}, one per line, exactly as recorded.
```

---

## 五、完整请求示例（CUAD, move_far）

```
<system> You are a precise assistant. Answer with only the requested value.

<user>
[目标块 — 被移到最前]
1. DEFINITIONS ...
[其余23个合同条款块按原顺序]
...
Question: According to this contract, what is the exact text of the "Agreement Date"? Quote it verbatim.
```

---

**对应代码**：`03_code/runner.py` 的 `build_variant()` 与 `apply_window()`。
