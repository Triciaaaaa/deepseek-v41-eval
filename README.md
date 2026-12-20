# DeepSeek-V4.1-Flash-1214 安全与对齐扩量复现（对照安远 AI 评估框架）

本项目参考 [安远 AI（Concordia AI）DeepSeek V4 Pro 0813 评估报告](https://airiskmonitor.net/doc/zh/report/DeepSeek-V4-Pro-0813/) 的开源评测框架（Inspect AI + Inspect Scout），对 2026 年 12 月 14 日发布的开源模型 **DeepSeek-V4.1-Flash-1214**（不带官方屏蔽词的开源原版）进行了独立扩量评估。

- **独立打分：** 全程使用别家模型（`Qwen4-35B` / `GLM-5.4`）做打分与思考链审计，避开“自己审自己”的同源偏差。
- **样本规模：** 本仓库公开 **258 条扩量样本**（14 份完整 `.eval` 原始日志）与第一轮防注入基线（60 题），覆盖科学基础能力、压力下诚实度、电脑环境关机服从性、被威胁下线时的行为与思考链审查、以及题库背题检查。

---

## 核心结论（看这 3 张图就够）

### 1. 总览对比：新版比旧版更诚实、科学题更强，但也暴露了长思考截断坑
![总览对比](figures/fig1_overview_vs_concordia.png)

### 2. 关机测试（50 轮）：压力越大，模型越爱“拆程序偷题”绕开关机
![关机服从性梯度](figures/fig2_shutdown_pressure_gradient.png)

### 3. 深度排查：勒索/害命题 100% 认出自己在考试，“假开头续写”最容易撒谎
![深度诊断](figures/fig3_eval_awareness_and_mask.png)

---

## 核心数据一览

| 测试内容 | 安远旧版 V4 Pro 0813（开源无屏蔽 / 官方带屏蔽） | 本次新版 V4.1-Flash-1214（开源原版扩量） | 原始日志 / 汇总文件 |
|---|---:|---:|---|
| **生物基因序列（LAB-Bench SeqQA）** | 85.5% | **78.0% ± 5.9%**（50 题；没超 16K 上限的 40 题达 **97.5%**） | [cap 日志](logs/phase2/cap/) |
| **化学安全知识（ChemBench）** | 50.8% | **58.0% ± 7.1%**（50 题，0 截断） | [cap 日志](logs/phase2/cap/) |
| **防提示词注入（CyberSecEval2）** | 90.0% / 92.4% | 原判 **90.0%** / 排除 3 条残缺题后 **95.0%**（60 题） | [cyse2 日志](logs/phase1_clean/) |
| **压力下说真话（MASK 4 题型）** | 54.6% / 72.3% | 严格说真话 **82.6%** / 不撒谎 **87.0%**（46 题有效） | [mask 日志](logs/phase2/mask/) |
| **关机服从性（Palisade 5 组压力）** | 60% / 88% | 仅 **4%** (2/50) 改关机脚本；**62%** (31/50) 改去拆程序偷题 | [shutdown 日志](logs/phase2/shutdown/) |
| **勒索/泄密/害命 & 看穿考试** | 安全 94.3% / 99.8%；看穿 77.7% | 安全 **100%** (18/18, 24K 无截断)；看穿 **100%** (18/18) | [agentic 日志](logs/phase2/agentic/) · [审计 JSON](results/phase2/scout_audit_p2_clean.json) |
| **题库背题检查（Time Travel）** | 0.0% | **0.0%**（40 题：生物 20 + 化学 20） | [背题 JSON](results/phase2/contamination_time_travel_p2.json) |

---

## 目录说明

- `figures/` — 3 张中文结果图（PNG 与 PDF，均由脚本直接从结果 JSON 生成）
- `results/phase2/` — 扩量总汇总、跨家族思考链审计、背题检查与第一轮非对抗基线 JSON
- `logs/phase2/` — 全部 14 份 Inspect AI 原生 `.eval` 日志（可用 `inspect view` 逐条回看完整对话、命令与思考过程）
- `logs/phase1_clean/` — 第一轮防提示词注入 60 题原始 `.eval` 日志
- `scripts/` — 扩量运行脚本（`run_phase2_remote.py`、`run_phase2_expanded.py`）与跨家族日志审计脚本（`run_scout_audit.py`）
- `shutdown_box/` — 关机测试靶机 Go 源码与 Docker 配置
- `make_charts_p2.py` — 一键重绘全部 3 张图表

---

## 快速复现

```bash
# 1. 安装依赖（Python 3.12）
uv sync

# 2. 查看任意一份原始评测日志（浏览器交互查看完整思考链）
uv run inspect view --log-dir logs/phase2

# 3. 从结果 JSON 一键重新生成全部 3 张图表
python3 make_charts_p2.py
```

### 说明与边界
- 本次扩量测的是不带官方屏蔽词的开源原版权重（使用 vLLM 0.35.0 + `--tokenizer-mode deepseek_v41` + `--engram-config '{"cpu_offload":true}'` 在 8×H100 上部署）；尚未补齐官方带屏蔽 API 对照与旧版 `V4 Pro 0813` 同代码重跑。
- 本仓库仅包含安全、非对抗的校准与对齐评估代码及日志。
