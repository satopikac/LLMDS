# LLMDS — 推理能力蒸馏中的过程监督与结果监督

[中文论文](publication/LLMDS-zh.pdf) · [English paper](publication/LLMDS-en.pdf) · [展示页源码](publication/index.html) · [后续实验](results/llm/paired/report/followup.md)

主仓库保留逐题评测指标，12k 详情去除了生成正文。复核重复率前，请将 Release 的 `LLMDS-raw-results-v1.0.zip` 在独立工作副本根目录解压，覆盖精简详情。压缩包同时含教师数据、SFT 数据、进展评分和日志，不含权重。SHA-256：`2541707b1894ed24636c48f918a64abc556dd74c69863698dd3b2f7407b6cdac`。

以下为原始研究计划，最终结论以论文为准。

课题 4：**大语言模型推理能力蒸馏中的过程监督与结果监督比较研究**（KD / Process Supervision / Reasoning）

## 核心科学问题

蒸馏小模型推理能力时，“教给学生什么”（只给答案 / 完整 CoT / 压缩关键步骤 / 带错误与纠正的轨迹）以及
“用什么标准筛选教师轨迹”（结果校验 / 过程校验 / 不校验），分别如何影响学生的**准确率、泛化与计算效率**？
过程正确性到底在什么条件下重要？

我们把它拆成两个正交的轴：

- **监督内容轴 Φ**：O（答案）、K（关键步骤）、F（完整含冗余）、Kv/S2（过度压缩）、E（错误+纠正）、C（内容破坏）、
  以及“学生视角进展”加权/剪枝；
- **监督校验轴**：无校验、结果校验 V_O、过程校验 V_P、受控错误注入（随机/系统性 × 比例 ρ × 是否有先验能力）。

理论（`docs/02_theory.md`）给出 5 个命题和可证伪假设 H1–H5，其中命题 5（argmax 保持）调和了 2025–26 年关于
“过程正确性是否重要”的相互矛盾的实证结论：**随机错误在贪心解码下几乎无害（方差项），系统性错误在 ρ≈1/2
处出现相变（偏差项），并被先验能力缓冲**。

## 两层实验

| 层 | 设置 | 作用 |
|---|---|---|
| Tier A 合成层 | 模 23 变量图推理（MVG），从零训练 10.7M 参数 GPT，可精确控制步骤、冗余、错误 | 因果、干净地检验命题；每格 2–3 seeds |
| Tier B 真实 LLM 层 | 教师 Qwen3-8B（思考=长 CoT，非思考=短 CoT），学生 Qwen2.5-0.5B/1.5B 全参 SFT；GSM8K 训练，GSM8K/SVAMP/MATH-500 评测 | 检验结论能否迁移到真实蒸馏 |

## 目录

```
docs/
  01_literature_review.md   文献调研（PRM/ORM、CoT 蒸馏、长短 CoT 与压缩、自我纠错、过程正确性之争、理论）
  02_theory.md              形式化、命题 1–5 与推导、假设 H1–H5、指标与统计方案
  03_experiment_design.md   两层实验的条件、指标、公平性控制、算力预算、时间线、风险
  04_results.md             结果报告（随实验更新）
synthetic/                  Tier A
  task.py                   MVG 生成器、7 种监督格式、5 种破坏、解析与过程评分
  model.py                  RoPE GPT（左填充生成）
  train.py                  训练 + ID/OOD-深度/OOD-干扰评测 + 前缀错误恢复测试
  run_suite.py              A1/A2/A3/A1L 实验网格调度
  analyze.py                汇总表与图 → results/synthetic/report/
llm/                        Tier B
  common.py                 数据加载、答案判定、算式链重算验证、受控错误注入
  gen_teacher.py            vLLM 教师采样（think / nothink）
  progress.py               学生视角进展 Δ_t（学生基座对正确答案对数概率的增量）
  build_sft.py              17 种监督条件的 SFT 数据（内容轴共享同一题目集合）
  sft.py                    全参 SFT（逐 token 权重，所有条件更新次数相同）
  evaluate.py               vLLM 贪心评测 + 过程有效率 + 系统性错误采纳 + 恢复测试
  run_llm_suite.py          SFT→评测流水线调度
  analyze_llm.py            汇总表、配对 bootstrap（Holm 校正）、图 → results/llm/report/
scripts/run_teacher.sh      教师生成全流程
results/                    所有运行产物（metrics.json / 日志 / 图）
```

## 复现

环境：容器 `llmds-env`（PyTorch + transformers 4.57），vLLM 装在 `cache/vllm-venv`。
vLLM/Triton 需要 `TRITON_LIBCUDA_PATH=/usr/local/cuda/compat/lib`。

```bash
# Tier A（约 6–8 GPU·小时 / 89+6 runs，单卡 24GB 足够，每卡可并行 2 个）
cd synthetic
python run_suite.py --exp A1 A2 A3 A1L --gpus 0,1,2,3 --per_gpu 2
python analyze.py

# Tier B
bash scripts/run_teacher.sh "4 5"                       # 教师短/长 CoT 采样
python llm/gen_teacher.py --split gsm8k_test --mode nothink --n 1 --temperature 0 \
       --out results/llm/teacher_test                    # 恢复测试用的教师前缀
cd llm
python progress.py --shard 0 --num_shards 2              # 学生视角进展（每个分片一张卡）
python build_sft.py                                      # 17 个条件的 SFT 数据
python run_llm_suite.py --student 0.5B --gpus 4,5        # SFT + 评测
python analyze_llm.py --student 0.5B
```

单卡 24GB 预算：0.5B 学生短 CoT 条件每个约 15–30 分钟 SFT + 5 分钟评测；长 CoT 条件约 1 小时；
教师生成在 24GB 卡上用 Qwen3-8B bf16 可跑（或换 Qwen3-4B）。

## 公平性要点

1. 内容轴所有条件使用**同一题目集合**，每步样本数、epoch、学习率一致 → 更新次数相同，差异只来自监督信号；
2. 训练 token 与推理 token 都被记录，用于计算效率比较；
3. 过程有效性由**算式链重算**判定（`common.check_equations`），在 3 万条教师轨迹上人工审查了误报模式；
4. 统计：跨 seed 均值±标准差（Tier A），题目级配对 bootstrap + Holm 校正（Tier B）。
