# E3 在 Windows + RTX 3050 (4GB) 上的操作指南

你的机器：**NVIDIA GeForce RTX 3050 Laptop，4GB 显存**，驱动 566.36 / CUDA 12.7。
结论：**E3 可以做，但只能用 0.5B–1.5B 的小模型，且上下文最长到 32K（0.5B 可到 128K）。**

---

## 一、为什么不能用主流模型

显存 = 模型权重 + KV 缓存 + 运行时开销。RTX 3050 只有 4GB，系统还要占用约 1GB，实际可用约 **3GB**。

| 模型（Q4 量化） | 4K | 16K | 32K | 64K | 128K |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | ✓ | ✓ | ✓ | ✓ | ✓ |
| Qwen2.5-1.5B | ✓ | ✓ | ✓ | ✗ | ✗ |
| Qwen2.5-3B | ✓ | ✗ | ✗ | ✗ | ✗ |
| Qwen2.5-7B | ✗ | ✗ | ✗ | ✗ | ✗ |

**推荐组合**：
- 想覆盖 4K–128K → **Qwen2.5-0.5B-Instruct (Q4)**
- 想模型稍大、牺牲长度 → **Qwen2.5-1.5B-Instruct (Q4)**，最长 32K

> 为什么小模型也能用：E3 要测的是"变量成本**随上下文长度和缓存命中的变化率**"（KV 缓存的内存带宽消耗），这个 scaling 规律在小模型上与大模型定性一致。论文中须注明"以 0.5B 模型作为成本代理（cost proxy），绝对成本不代表前沿模型"。

---

## 二、为什么不用 vLLM

vLLM 官方主要支持 Linux，Windows 上安装困难。改用 **llama.cpp 的 `llama-server`**：
- 原生支持 Windows + CUDA，安装简单；
- 提供 OpenAI 兼容接口 `/v1/chat/completions`；
- 支持 GGUF 量化，显存占用低；
- 我的 `e3_gpu_cost.py` 可以直接连它。

---

## 三、步骤

### 1) 装 llama.cpp（Windows，CUDA 版）

从 https://github.com/ggml-org/llama.cpp/releases 下载 CUDA 12 版的
`llama-<版本>-bin-win-cuda-x64.zip`，解压到例如 `D:\llama\`。

### 2) 下载模型（GGUF Q4）

从 Hugging Face 下 `Qwen2.5-0.5B-Instruct-GGUF`（Q4_K_M），例如：
`qwen2.5-0.5b-instruct-q4_k_m.gguf`

### 3) 启动服务

```powershell
cd D:\llama
.\llama-server.exe -m D:\models\qwen2.5-0.5b-instruct-q4_k_m.gguf `
  -c 131072 -ngl 99 --port 8000 -fa on
```

- `-c 131072` 把上下文开到 128K（用 0.5B 时可行；1.5B 请改 32768）；
- `-ngl 99` 把全部层放到 GPU；
- 显存不够就去掉 `-c` 的大值或换更小的量化。

### 4) 跑 E3

另开一个 PowerShell，在材料包根目录：

```powershell
pip install openai
python experiments\e3_gpu_cost.py --mode run `
  --base-url http://localhost:8000/v1 `
  --model qwen2.5-0.5b-instruct `
  --lengths 4096 16384 32768 65536 131072 `
  --repeats 30 `
  --gpu-hourly-usd 0.20 --kwh-usd 0.60 `
  --outdir results
```

> `--gpu-hourly-usd` 用你所在地区的租价或电费按小时折算；`--kwh-usd` 用当地电价。
> 结果写到 `results/e3_gpu_cost_raw.csv`。

### 5) 检查

脚本会打印每个长度的平均延迟和租用成本。若某长度 OOM，把该长度从 `--lengths` 去掉即可。

---

## 四、成本口径（论文中要报两种）

清单要求至少报两种：

1. **租用口径**：`GPU 时价 × 占用时间`；
2. **能耗口径**：`能耗(J) / 3.6e6 × 电价` + `硬件折旧分摊`。

脚本已自动记录 `rental_cost_usd` 和 `energy_cost_usd` 两列。
RTX 3050 Laptop 的功耗上限是 60W（见 nvidia-smi 的 Pwr:Usage/Cap），脚本通过 `nvidia-smi --query-gpu=power.draw` 实时读取。

---

## 五、这一项的局限（必须在论文里写明）

1. 用的是 **0.5B/1.5B 小模型**，绝对成本不代表前沿大模型；
2. 上下文只到 32K–128K，视模型而定；
3. 单机单卡，未测并发；
4. 结论应表述为"**成本随上下文长度的 scaling 关系**"，而非"某个具体模型的真实美元成本"。

如果审稿人要求前沿模型的成本，需要租云 GPU（如 A100/H100 按小时计费）重跑，本机做不到。
