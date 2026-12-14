# 结果报告（初步，随实验更新）

自动生成的完整表格：`results/synthetic/report/summary.md`（Tier A）、`results/llm/report/0.5B/summary.md`（Tier B）。
本文档给出解读。**截至 2026-12-12 21:08（节点时间）：Tier A A1 已落盘 22/27，A1L 1/6，A2 0/12，A3 0/50；Tier B 已完成 `vout`、`vproc` 两组正式评测。** 长 CoT shard 1 仍在采样，shard 0 和 GPU 进展打分冒烟任务仍阻塞。任务状态和恢复条件见 §4。

---

## 1. Tier A：合成任务 A1（监督内容，2 seeds × 12k 步）

| 条件 | ID 准确率 (s0 / s1) | OOD-干扰 | OOD-深度 | 首次 ID≥50% 的步数 | 恢复：clean → error |
|---|---|---|---|---|---|
| O（只学答案） | 7.6 / 6.3 | 6.0 / 4.7 | 5.0 / 4.5 | 未达到 | – |
| Kv（只写结果值） | 8.9 / 12.1 | 5.6 / 4.9 | 4.8 / 0.7 | 未达到 | – |
| S2（两步合并） | 8.4 / 85.8 | 4.4 / 47.1 | 3.3 / 6.7 | — / 10k | – |
| K（关键步骤） | 80.9 / 15.8 | 42.2 / 11.3 | 5.7 / 2.8 | 8k / — | 66.7 → 4.5 |
| C（结构保留、数字随机） | 6.6 / 6.6 | 7.1 / 5.3 | 5.7 / 4.5 | 未达到 | 6.2 → 6.2 |
| **E（错误+纠正）** | **94.3 / 97.5** | 63.6 / 80.7 | 70.0 / 94.0 | **8k / 4k** | **99.3 → 99.1** |
| E-mask | 28.0 / 96.6 | 14.9 / 76.7 | 10.2 / 80.3 | — / 6k | 78.1 → 77.9 |
| F（完整含冗余） | 100.0 / 12.2 | 86.0 / 6.7 | 87.0 / 4.0 | 6k / — | 74.5 → 2.5 |
| **F-PW（冗余步骤损失权重 0.1）** | **100.0 / 99.5** | **100.0 / 93.8** | **99.7 / 91.5** | **4k / 4k** | 99.9 → 1.9 |

随机水平为 1/23 ≈ 4.3%。所有数字为百分比。

![A1](../results/synthetic/report/A1_content.png)

### 主要发现

1. **H1（过程 vs 结果）在当前任务和预算下得到初步支持。** 两个 seed 的答案监督组（O）ID 准确率为 7.6% / 6.3%，接近 4.35% 的均匀猜测基线，低于多个逐步格式。这是固定架构与训练预算下的经验结果，不能据此判定答案监督不可学习或该函数不可表示。

2. **新现象：学习呈相变式跃升，且在固定预算下高度依赖随机种子。** F、K、S2、E-mask 都是“一个 seed 学会、另一个 seed 停在随机水平”。学习曲线显示准确率先在随机水平平台期停留，然后在几千步内跃升到 80–100%。**固定训练步数下的终点准确率会把“学得慢”误判为“学不会”**，因此加入了 A1L（30k 步）实验，并把“首次达到 50% 的步数”作为学习速度指标。

3. **E 与 F-PW 的主要作用之一是让相变“提前且可靠”。** 只有这两个条件在两个 seed 上都学会（4k–8k 步），而且方差最小。这把 H3/H5 细化为一个优化层面的结论：错误+纠正数据和进展加权不只是改变“学到什么”，还改变“能否及时学到”。

4. **H5（进展加权）得到支持。** F-PW 在两个 seed 上都最早学会（4k 步），OOD 泛化最好（干扰 94–100%，深度 92–100%）。对比 K（直接删掉冗余步骤）：K 深度泛化只有 3–6%。**降低冗余步骤的权重 ≠ 删除冗余步骤**：保留了按拓扑序计算的“脚手架”结构，同时把梯度集中在关键步骤上。

5. **H2（压缩–容量权衡）得到部分支持。** Kv（删除步内操作数）在两个 seed 上都失败，符合命题 4“删除支撑 token 等价于加倍单步负担”。S2（合并两步）能学会但深度泛化很差（6.7%）。**压缩后的轨迹（K、S2）即使在分布内学会，深度外推也几乎为零**，而完整轨迹（F、F-PW）与纠错轨迹（E）能外推到 9–12 步。

6. **H3（错误+纠正）：恢复率差异巨大。** 在推理链中点强制注入一个错误结果后，K、F、F-PW 的准确率从 67–100% 跌到 2–5%（错误被忠实地传播），E 几乎不受影响（99.3 → 99.1）。E-mask 在学会的 seed 上同样能恢复。掩码与否的效应在 s0/s1 间不一致，等待 A1L 判定。

7. **“结构而非内容”在从零训练时不成立。** C（保留 K 的结构但所有数字随机）在两个 seed 上都是随机水平。文献中“数字错误几乎无害”的结论来自已有算术能力的预训练学生；命题 5 预测先验能力会缓冲错误，这正是 A3“scratch vs skilled”要检验的。

---

### 新增已完成结果（第三种子与长训练）

| 完成任务 | ID | OOD-干扰 | OOD-深度 | 恢复：clean → error |
|---|---:|---:|---:|---:|
| A1 `O_s2` | 6.52% | 8.67% | 4.83% | — |
| A1 `Kv_s2` | 87.62% | 58.22% | 54.00% | — |
| A1 `S2_s2` | 89.81% | 31.78% | 4.17% | — |
| A1 `E_mask_s2` | 98.05% | 86.89% | 95.00% | 99.40% → 99.40% |
| A1L `E_s0`（30k 步） | 99.81% | 94.67% | 97.67% | 99.87% → 99.87% |

`Kv` 的第三种子能学会并部分外推，因此前两个种子的低分不能解释为删除操作数后无法学习。`S2` 第三种子仍显示 ID 学会不等于深度外推。`E` 在 30k 步的结果目前只有一个种子，尚不能判断延长训练能否缩小 `K` 与 `E-mask` 的种子差异。

## 2. Tier B：真实 LLM 蒸馏（进行中）

### 2.1 教师轨迹

| 项目 | 数值 |
|---|---|
| 非思考模式（短 CoT），GSM8K train × 4 | 29,892 条，答案正确率 95.1%，平均 293 token，截断 25 条 |
| 至少有一条正确样本的题目 | 7,266 / 7,473 |
| 测试集贪心解答（恢复测试前缀） | 1,319 题，正确率 93.0%，平均 303 token |
| 思考模式（长 CoT），GSM8K train × 2 | 两个采样进程可见（shard 1 已重启）；尚无完整分片落盘 |

### 2.2 过程验证器审计：自然“幸运样本”极少

过程校验依赖于 `common.check_equations` 对显式算式的重算。最初的正则实现把 `2 * 10 - 3 = 20 - 3 = 17` 中的第一个 `20` 当成“声称的结果”，把 `2x + 12 + 1 = 16` 中的 `12 + 1` 当成算式，导致**答案正确但过程“无效”的样本占 6.0%**。逐类审查误报并改为“整条等式链 + 上下文排除”的解析后：

| 统计 | 朴素正则 | 修正后 |
|---|---|---|
| 答案正确样本中“过程无效”（幸运样本）比例 | 6.0% | **0.23%**（64 / 28,421） |
| 答案错误样本中“过程无效”比例 | — | 5.1% |
| 答案正确样本中含可验证算式的比例 | 79.5% | 84.6% |

两点含义：

- **两种筛选策略的候选集很接近，但选出的轨迹不一定相同。** `vout` 和 `vproc` 各自抽样；0.225% 是答案正确轨迹的自动标记比例，不是自然过程错误率，也不能据此推断两种策略的性能差异为零。
- **算术重算只验证能识别的等式。** 没有识别到等式的轨迹也会通过当前校验；通过不能证明推理正确，更不能据此判断错误出在列式还是计算。

### 2.3 受控错误注入的覆盖率

旧生成器为 `vproc` 和注入组分别抽样；直接比较目标文本会把抽样差异误当成注入。修订后的 `llm/build_sft.py` 使用同一条 `vproc` 轨迹生成三个注入组。临时目录离线验证通过：7,263 题逐题匹配，`rand_r1` 实际改写 5,140 条轨迹（5,140 条算式），`sys_r05` 改写 1,759 条（2,875 条算式），`sys_r1` 改写 3,425 条（5,559 条算式）。`sys_r05` 在轨迹级以 0.5 概率注入，不是对全部算式强制达到 50%。以上是修订版数据审计，不是模型训练结果；现有训练输入、在跑任务及检查点未改动。

### 2.4 已完成的学生

Qwen2.5-0.5B，seed 0，7,263 题 × 3 epochs。数据来自 `results/llm/eval/0.5B/{vout,vproc}_s0.json`。

| 筛选条件 | GSM8K（n=1,319） | SVAMP（n=1,000） | MATH-500（n=500） | 恢复测试（n=873，干净 → 错误前缀） |
|---|---:|---:|---:|---:|
| `vout`：答案正确 | 47.31% | 55.00% | 28.00% | 68.73% → 2.63% |
| `vproc`：答案正确且通过算式检查 | 44.96% | 55.70% | 29.40% | 69.30% → 2.98% |

筛选策略的差异在三个数据集上方向不一致，目前只有一个训练种子，不能下结论说哪种更好。两组在错误前缀下都明显退化。这组比较检验的是**如何筛选短推理轨迹**，不是答案监督与过程监督的直接比较；后者需看同题集合的 `O` vs `short`。

---

**仅训练完成、待补评测：** 旧版 `rand_r1_s0` 与 `sys_r05_s0` 均已保存 `train_stats.json` 和 `model.safetensors`，离线检查确认每个文件的 290 个张量区间连续且载荷长度与文件一致；未发现对应评测 JSON。节点恢复后可直接从这些检查点评测，不必重训。它们仍属于旧版输入，不能作为修订版同源注入对照。

## 3. 假设检验现状

| 假设 | Tier A 证据 | Tier B 证据 | 状态 |
|---|---|---|---|
| H1 过程 > 结果 | O 在所有条件下为随机水平 | 待 O vs short | Tier A 支持 |
| H2 压缩–容量权衡 | Kv 失败；K/S2 深度外推为零 | 待 long / key_* | 部分支持 |
| H3 错误+纠正 | E 恢复率 99% vs K/F 2–5%；学习更可靠 | 待 short_E | 恢复部分支持；掩码待 A1L |
| H4 过程正确性 = 偏差 + 方差 | C 从零训练失败；A3 进行中 | 自然幸运样本仅 0.23%；待 rand/sys | 进行中 |
| H5 进展加权 | F-PW 两 seed 最早学会、OOD 最好 | 待 long_pw / key_prog | Tier A 支持 |

---

## 4. 基础设施事件与续跑

### 2026-12-12 运行与决策记录

- **约 19:57**：长 CoT shard 1 停止输出，多条 `nvidia-smi` 查询卡住。之后 shard 1 重启，但不能据此认定节点已恢复稳定。
- **20:44**：合成实验两套调度器、两个长 CoT worker、`rand_r1` 和 `sys_r05` SFT 进程可见。进程存在不等于有新产出；`progress.py` 冒烟进程处于 `D` 状态，未发现完成产物。未启动重复任务，也未查询或重置 GPU。
- **本轮实现**：同源注入修复及 7,263 题对照验证见 §2.3；旧版训练产物保留，不能和修订版混作同源对照。进展打分代码审查还发现分段编码与一次性编码可能在段落边界产生不同 token，以及预填充计算了不需要的全词表 logits；两者尚未改变或完成实测。
- **进展打分验证**：本地 Qwen2.5-0.5B CPU FP32 对照通过：固定分段 token 序列时，三个边界的缓存／无缓存评分最大绝对差为 `3.10e-6`，相邻评分增量最大绝对差为 `4.65e-6`，均小于 `1e-4`。同一用例的三个边界，分段编码均与一次性编码不同；因此只验证了缓存实现对同一 token 序列的数值一致性，不代表两种编码口径等价。核对两个长 CoT 文件的题目覆盖后才启动全量打分。修订版校验数据应使用独立的输出、检查点及评测路径，避免按旧产物跳过训练。
- **全量续跑提交**：`scripts/resume_after_reset.sh` 已改为带锁的依赖队列，先让已有 worker 释放对应资源，再补齐 Tier A、验证长 CoT 覆盖和进展打分，并在 `results/llm/paired/` 中运行 0.5B 全条件和 1.5B 规模对照，各两个种子。只有两个实验分支均正常结束才记录 `ALL_DONE`。首次提交卡在容器 shell 初始化调用的 `nvidia-smi`。改用跳过启动配置的 Bash 后，于 **20:57:54** 确认后台队列启动（`results/llm/paired/pipeline.log`）；两个分支都在等原有 worker。此时 A1 已落盘 20/27，A1L 0/6，A2 0/12，A3 0/50（首个浅层预训练进程可见）。长 CoT shard 0 最后记录 4,338/7,474、20:37 后无更新，vLLM 引擎瞬时状态 D；shard 1 重跑记录 1,730/7,472，20:57 仍更新。`rand_r1` 到 681/681 步、`sys_r05` 到 640/681 步，尚无新增最终评测；旧 GPU 冒烟进程仍见 D 状态。未重启 GPU 或停止 worker。
- **21:08 恢复检查**：内核在 20:26:49 记录 `NVRM Xid 109 / CTX SWITCH TIMEOUT`（`0000:d3:00`，vLLM），之后同一 PCI 设备报 Xid 61 和 45。7 个 `nvidia-smi` 进程仍在 D 状态，shard 0 引擎还卡住；shard 1 已推进至 2,438/7,472。续跑队列进程仍在，尚未通过等待条件。应用侧重试不能解除内核等待；没有重置设备或重启节点，以免中断 shard 1。恢复顺序：由管理员检查故障设备并协调维护窗口 → 确认 GPU 查询和小型 CUDA 运算均正常、旧 worker 已退出 → 若原队列还在则观察其自动推进，否则仅启动一个续跑实例。优先补缺失结果；不覆盖已完成产物。

待恢复时以 PCI 地址定位设备：`/proc/driver/nvidia/gpus/.../information` 确认 `0000:d3:00.0` 的设备节点为 `/dev/nvidia5`（NVIDIA A800-SXM4-80GB）。两个 vLLM 引擎均持有六个 `/dev/nvidia*` 节点的句柄，因此仅凭句柄不能判断各自实际运行在哪个 PCI 设备上，也不能将设备 minor 与容器中的 CUDA 逻辑序号直接等同。

旧版两项待补评测不在 `paired` 队列内。节点恢复且确认旧验证调度器已退出后，如有不与全量队列冲突的空闲 GPU，可在容器 `/workspace/LLMDS/llm` 目录内执行以下命令（`RESUME_GPU` 由操作者设为已确认空闲的卡号）。调度器跳过已有评测，SFT 根据 `train_stats.json` 跳过训练：

```bash
env -u LLMDS_RUN_DIR python run_llm_suite.py --student 0.5B \
  --conds rand_r1,sys_r05 --seeds 0 --gpus "${RESUME_GPU:?set an idle GPU index}"
```


## 运行日志 2026-12-12 21:20

- **故障：** 20:26（PCI `0000:d3:00.0`，`/dev/nvidia5`）与 21:09（PCI `0000:9a:00.0`，`/dev/nvidia4`）各发生一次 NVIDIA Xid 109 `CTX SWITCH TIMEOUT`（随后 Xid 61/45），两次均由长 CoT 教师采样的 vLLM 引擎触发。驱动恢复期间，同节点其他 CUDA 进程和 `nvidia-smi` 都卡在内核锁上（`D` 状态，`os_acquire_rwlock_write`），故障上下文销毁后才恢复。触发原因未确定。
- **损失：** 长 CoT shard 0 在 4,338/7,474 个采样处报 `EngineDeadError`；旧版 `gen_teacher.py` 只在结束时写盘，进度全部丢失。旧版 `sys_r05_s0` 训练完成，但评测时 vLLM 显存探测因同卡其他任务释放显存而断言失败。
- **修复：** `gen_teacher.py` 改为每 400 题追加写入 `*.partial.jsonl` 并可断点续跑，结束时按原顺序合并为最终分片（已用 6 题 / 每块 2 题的小测试验证）。`run_llm_suite.py` 的评测步骤失败后最多重试 3 次。shard 0 已在 GPU 4 用新脚本重跑；shard 1 重跑仍是旧脚本（不能断点续跑）。`sys_r05_s0` 补评测排在旧版验证轴队列结束之后。
- **进展打分冒烟测试**已产出 30 条 `results/llm/smoke/progress/progress_shard0.jsonl`。
- **新完成结果（旧版验证轴，seed 0，Qwen2.5-0.5B）：** `rand_r1` GSM8K 40.6 / SVAMP 55.1 / MATH-500 23.4；`vout` 47.3 / 55.0 / 28.0；`vproc` 45.0 / 55.7 / 29.4。都是单种子结果，尚未做显著性检验。
- **A1 第三个种子：** O 6.5、K 94.8、Kv 87.6、S2 89.8、F 38.2、F-PW 100.0、E 95.7、E-mask 98.0（ID 准确率 %）。A1L（30k 步）：E_s0 99.8，K_s0 99.0。

## 运行日志 2026-12-12 21:40

- GPU 5（PCI `0000:D3:00.0`）上的长 CoT shard 1 重跑从 21:19:35 起不再推进（3,310/7,472 个采样），卡温降到 32°C，vLLM 引擎空转。期间没有新的 Xid。21:28 停掉该进程后，引擎在驱动里清理时一直挂着，占住驱动锁，导致 `nvidia-smi`、容器内新开的 bash（启动时会调用 `nvidia-smi`）和一个 A3 训练进程进入 `D` 状态。旧脚本没有中间产物，shard 1 需从头生成。
- GPU 4、5 的 `nvidia-smi` 利用率显示为 0%，功耗和时钟读数为 `Unknown Error`。但 GPU 4 实际在正常生成，卡温 59°C，分块持续落盘，所以这两张卡的遥测读数不可信。
- 兜底方案：`scripts/shard1_on_gpu4.py` 等 shard 0 结束后，在 GPU 4 上用可续跑脚本生成 shard 1。GPU 5 需管理员按 PCI 地址检查或重置。

## 运行日志 2026-12-12 22:05：动态 GPU 分配

- 新增 `gpu_pool.py`：用 `nvidia-smi` 查询各卡空闲显存，按空闲量排序选卡（30 秒超时，驱动卡死时视为无卡可用）；派出任务后在 `results/.gpu_claims/` 写入 3 分钟的占用标记，避免多个调度器在新任务尚未分配显存时选中同一张卡。
- `synthetic/run_suite.py` 与 `llm/run_llm_suite.py` 的 `--gpus` 默认改为 `auto`（也可给出候选卡列表）。合成任务每卡最多 `--per_gpu` 个、需 16 GiB 空闲；学生任务每卡一个，0.5B 需 40 GiB、1.5B 需 60 GiB 空闲，评测的 vLLM 显存预留分别降到 0.3 / 0.4。失败任务会重新排队一次。
- `scripts/resume_after_reset.sh` 已重启：Tier A 不再等待 Tier B；缺失的教师分片、进展打分（按可用卡数切分片，最多 6 片）和学生训练都按空闲显存选卡；0.5B 与 1.5B 两个学生队列并行，共享全部 GPU。
- GPU 5 上的长 CoT shard 1 在 21:19 后无输出、卡温降到空闲水平，已停止并用分块保存的新脚本从头重跑。
- 旧版验证轴 `wrong_s0`、`wrong_ctrl_s0` 首次评测因 GPU 0 显存不足失败，已在 GPU 2 以 0.3 显存预留补评测；`wrong_s0`：GSM8K 43.2 / SVAMP 56.8 / MATH-500 25.0。

## 运行日志 2026-12-12 22:15：验证轴配对检查

- 当前 `build_sft.py`（20:44 修改）中，`vproc`、`rand_r1`、`sys_r05`、`sys_r1` 共用同一条原始轨迹 `base`，篡改条件只改数字。用当前代码重建验证轴到临时目录并逐题比对：7,263 题中，`rand_r1` 与 `vproc` 只差数字的 5,135 题、完全相同 2,123 题；`sys_r1` 分别为 3,423 / 3,838；`sys_r05` 为 1,757 / 5,504；结构不同的仅 2–5 题，与篡改函数报告的改动条数一致。`sys_r1` 实际改动 3,425 条轨迹（47%）、5,559 个乘法算式。
- **旧版验证轴数据（`results/llm/sft_data/`，19:44 用旧代码生成）不配对**：三个篡改条件中各有 5,351 题（74%）使用了与 `vproc` 不同的轨迹。因此旧版 `vproc` 与 `rand_r1` / `sys_*` 的差异混入了轨迹抽样差异，**不能作为过程正确性的因果比较**；旧版 `vout` / `vproc` / `wrong` / `wrong_ctrl` 本身的构造不受影响。
- 正式结果以 `results/llm/paired/` 为准：流水线在构建数据时使用当前代码，验证轴 7 个条件 × 2 个种子全部重跑。

## 运行日志 2026-12-13 13:20：全量流水线完成

- 时间线：23:28 进展打分（6 分片、6 卡）→ 23:49 构建数据 → 0.5B / 1.5B 学生并行 → 01:45 Tier A 完成 → 03:50 Tier B 完成（`ALL_DONE`）。0.5B 34/34、1.5B 14/14 任务成功，无重试。
- 报告：`results/synthetic/report/summary.md`、`results/llm/paired/report/{0.5B,1.5B}/summary.md`（含逐题配对 bootstrap + Holm）。
- 解读注意：长 CoT 类条件在 4,096 token 评测预算下截断率很高（0.5B：long 68.9%、key_prog 88.1%、long_pw 86.5%），“long < short” 主要混入了不终止/超预算，需更大预算重评或报告未截断子集；A3 两个种子间方差极大（如 scratch/none 55.3±44.7），据此下结论前需增加种子。

### 2026-12-13 18:12 — Per-user thread limit
- The relaunched follow-up reached ~3.9k of the 4096 per-user task limit (`ulimit -u` counts threads): each sft process had 291 threads, each synthetic `train.py` 83, each vLLM engine ~250. Near the cap, fork and thread creation fail ("No child processes").
- Fix: `followup.sh` exports `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=2 TOKENIZERS_PARALLELISM=false`. Both schedulers stop launching jobs while the user has ≥3000 threads (`gpu_pool.user_threads()`). After the restart: sft ~11 threads/process, `train.py` 7, vLLM engine ~51, ~800 total with 30 jobs.
- Partially trained runs were discarded (no mid-run checkpoints): synthetic A1 seed 4 (S2/C/E/E_mask) and Aerr. Finished checkpoints, evals and `metrics.json` were kept and are skipped.
- A synthetic job OOM'd when LLM jobs on the same GPU grew after it started. `run_suite.py` now re-queues failed jobs (`--retries 2`). `scripts/synthetic_retry.sh` runs a second pass after the current scheduler exits.

### 2026-12-13 18:30 — Automatic cleanup and retry
- `scripts/ckpt_janitor.py` deletes a student's `model.safetensors` 5 minutes after its last needed evaluation is written (main eval, plus the 12k re-eval for long-CoT conditions); deletions go to `results/cleanup_20261213.log`. It exits once no follow-up scheduler is running.
- Re-evaluation jobs skip SFT and start vLLM immediately, so they fail when SFT jobs on the same GPU grow after the GPU was picked (`Free memory on device ... less than desired`). `run_llm_suite.py` now tries evaluation 6 times, 2 minutes apart, and re-queues failed jobs twice (applies to new launches). `scripts/followup_retry.sh` re-runs `followup.sh` up to 3 times after the current pass until `FOLLOWUP_DONE`; it replaces `synthetic_retry.sh`, which was stopped to avoid two synthetic schedulers.

### 2026-12-13 18:44–18:56 — GPU 1 driver faults
- GPU 1 (PCI 22:00) logged Xid 45 at 18:44, which crashed 1.5B `long_s2` with "CUDA error: unspecified launch failure". At 18:53 it logged Xid 109 (CTX SWITCH TIMEOUT) for every process on it: two Aerr runs, one 0.5B sft and one vLLM engine. These processes kept spinning with no GPU context (0 MiB in use).
- GPU 1 is excluded for the rest of the run. `results/.gpu_exclude` lists it, `gpu_pool.pick` skips listed GPUs, and `scripts/gpu_exclude_keeper.sh` refreshes its claim marker every 30 s so schedulers started before the change skip it too.
- The jobs stuck on GPU 1 were killed and re-queued on other GPUs (1.5B re-eval `long_s0`, ablation `long_pw_l05_s0`, the 0.5B sft; the synthetic Aerr seed-2 runs are picked up by the retry pass). Five GPUs remain, so the finish-time estimate moves back by roughly 20%.

### 2026-12-13 19:13 — Per-GPU job cap
- With five GPUs, cards ran four to five jobs each. Jobs that started with enough free memory later failed when neighbours grew: ablation `key_prog_g70_s0` hit OOM in training, 1.5B `vout_s2` failed vLLM start-up three times after training finished, and synthetic `Aerr/E_e0.7_s2` hit OOM.
- `scripts/gpu_guard.py` replaces `gpu_exclude_keeper.sh`. Every 20 s it marks as claimed both the GPUs in `results/.gpu_exclude` and any GPU already running 4 compute processes, so running schedulers stop adding jobs there. It exits when the follow-up driver scripts are gone. Failed jobs are re-queued; jobs whose training finished only re-run evaluation.
