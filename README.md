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

This repository contains code and selected documentation. Historical directory trees in the experiment notes also describe datasets and run outputs. For published artifacts, see the ancillary materials linked on the arXiv paper page. Follow the original licenses when obtaining external datasets. The repository license applies to the research code.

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
