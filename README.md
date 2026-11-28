# Measuring and Charging for Retained Context in Long-Context LLM Services

Experiment code for the paper by Yi Lu, Qianshi Lin, Yumeng Yang, and Hongxia Wang ([arXiv:2611.24071](https://arxiv.org/abs/2611.24071)). The study examines the quality contribution and serving costs of retained LLM context, then compares billing rules in simulation.

| Experiment | Code | Purpose |
| --- | --- | --- |
| E1 | [Tariff simulation](E1_成本仿真/code/README.md) | Compare tariffs, cost coverage, and session bill distributions offline |
| E2 | [Context utility](E2_上下文效用/README.md) | Run and score context ablations and analyze distance effects |
| E3 | [Serving costs](E3_GPU成本/E3_windows_guide.md) | Measure local inference and cache behavior with llama.cpp |
| E4 | [Cross-provider switching](E4_跨API切换/README.md) | Measure cold and warm requests and analyze switching costs |

## Quick start

From the repository root, run the offline simulation with Python 3.10 or later. It does not require credentials.

```sh
python "E1_成本仿真/code/pricing_experiments.py" --outdir results
python -m unittest discover -s "E1_成本仿真/code" -p "test_*.py"
```

E2 and E4 live API runs require your own credentials and may incur provider charges. Use the environment variables documented in each experiment and keep credentials out of Git. E3 requires a compatible local model and serving setup. Provider prices embedded in the analysis are the study inputs.

## Reproduce the main context-utility analysis

The [E2 analysis CSV](E2_上下文效用/02_results/main_cuad_code.csv) contains 3,032 scored analysis records from the main CUAD and BigCodeBench runs. It preserves the original row order and scores, with task IDs remapped to stable labels. It contains condition labels, block and distance measurements, and stored quality metrics. It excludes contract and prompt text, model answers, and raw API logs.

```sh
python "E2_上下文效用/03_code/analyze_final.py"
```

The `longdoc` test column gives the five RMSE values reported in Figure 1c. To rerun the confidence intervals, place `repl_second_model_qwen.csv` from the arXiv ancillary package in the same `02_results/` directory and run `E2_上下文效用/03_code/ci_report.py`. The figure script also uses the existing interval CSV and the benchmark and simulation CSVs from the [arXiv ancillary materials](https://arxiv.org/abs/2611.24071). Its Figure 1c panel uses the reported rounded RMSE values.

Follow the original licenses when obtaining external datasets. The repository MIT license applies to the research code.

## Citation

```bibtex
@misc{lu2026retainedcontext,
  title = {Measuring and Charging for Retained Context in Long-Context LLM Services},
  author = {Lu, Yi and Lin, Qianshi and Yang, Yumeng and Wang, Hongxia},
  year = {2026},
  eprint = {2611.24071},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2611.24071}
}
```
