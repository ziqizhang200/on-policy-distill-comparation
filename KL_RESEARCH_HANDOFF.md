# 在线策略蒸馏研究交接｜初始化与双向 KL

## 接手前五分钟

1. 先读 [AGENTS.md](AGENTS.md)、[README.md](README.md)、[STAGE.md](STAGE.md)、[Interface.md](Interface.md)。论文任务再读 [开题交接](Papers/OPENING_REPORT_HANDOFF.md)、[论文目录说明](Papers/README.md) 与 [正式报告](Papers/output/开题报告-基于在线策略蒸馏的大语言模型后训练方法研究.docx)。保留未提交的报告。用户偏好实验正常运行时静默，异常时本机提醒，不要再安排定时聊天轮询。按 AGENTS.md 最新分工执行，凡使用 GPT-6.1 Terra 均用 max。
2. 旧 102 项遍历和补评已停用，禁止重启。原 4×5 与六臂验证均已完成；六臂最终结果见 `trial/summary/final/summary.json`，恢复完成状态见 `trial/recovery-2026-12-28-1743-offline/manager-status.json`，不要重复启动六臂。原 `trial/manager-status.json` 保留失败状态，不能将其误读成恢复后的状态。
3. 六臂运行固定代码 `3b60b4010711b939efa7fb4cd3d335493ec1ec53`；新一轮固定权重计划固定代码 `a839e128b645cb1760352d3d5ba9844166173cc1` 和独立执行工作树。换机时须恢复 D 盘的本地权重、数据、逐题预测与计划并校验哈希。Git 仅含代码和文档。

### 最新状态与下一轮计划

六臂单种子验证已完成；表内为 128 条验证样本上的有序函数名与参数严格联合匹配题数，不执行真实工具：

| 起点 | gap | uniform | js |
|---|---:|---:|---:|
| 32 | 99 | 98 | 99 |
| 256 | 104 | 103 | 102 |

gap 相对 uniform 在 32 起点由错变对 7 题、由对变错 6 题，在 256 起点分别为 2 题和 1 题，均净多 1 题；尚无充分证据说明位置选择有效。此前五臂训练日志的阶段审计中，各臂分别有 194、197、206、207、197 个步骤的 k=0，分母各为 256，约 76%—81% 的步骤完全使用 RKL；此统计未包含第六臂。独立在线轨迹导致跨臂实际 k/T 不一定相等。单训练种子和同一批验证题限制结果解释。

原 `32-js` 评估因请求 Hugging Face 元数据时发生 SSL 错误而失败，原管理状态与失败文件保留；随后按固定版本离线恢复，复评已训练的 32-js、完成 256-js 与最终汇总。恢复管理状态于 2026-12-28 20:05:37（UTC+08:00）记录 `complete`，事件和核验细节见 `trial/recovery-2026-12-28-1743-offline/INCIDENT-2026-12-28.md`。恢复目录中的状态与原失败状态各自描述不同阶段。

下一轮在每个有效响应位置使用 `αF+(1−α)R`，检验混合比例与初始化的关系：按 α=0.50、0.25、0.75、0.10、0.90 依次配对 32 和 256 起点，共十臂；固定 seed 42、256 步和原 128 条验证数据，复用原矩阵的纯 FKL 和 RKL 等对照。按题比较各起点相对 FKL、RKL 的纠正与退化，报告比例与起点的交互；单种子曲线仅供探索，不在测试集选择比例。固定权重目标与管理器的参数、日志和准备命令见 [Interface.md](Interface.md)。

输出目录为 `D:\opdistill\experiments\2026-12-28-fixed-alpha-kl`，来源为 `D:\opdistill\experiments\2026-12-27-init-divergence-grid\plan-ready.json`；执行工作树 `D:\opdistill\worktrees\fixed-alpha-kl`，冻结代码 `a839e128b645cb1760352d3d5ba9844166173cc1`。2026-12-28 21:15:20（UTC+08:00）只读快照：管理状态 `running / train`，首臂 `32-fixed_050` 第 1 次尝试进行中，状态文件尚无步数，汇总尚未生成，`STOP` 不存在。后续查该目录下 `manager-status.json`、`arms/`、原始运行与评估记录以及 `summary/`，勿重复启动。

### 历史现场快照（2026-12-28 12:16，已过期）

本节保留当时的现场和只读命令，不能用作当前运行状态；最新完成状态见上文。

2026-12-28 12:16:10（北京时间，UTC+08:00）只读检查：管理状态为 `running / train-32-uniform`，第二臂训练进行至 66/256 步。`32-gap` 训练、128 条验证及该臂汇总均已完成；`STOP` 不存在，六臂最终汇总尚不存在。运行中的阶段和进度会继续变化，以状态文件为准。

已完成的 `32-gap` 在 128 条验证样本上的**有序函数名与参数严格联合匹配**为 99/128；同批起点、续训 SFT、FKL、RKL 分别为 101/128、105/128、105/128、95/128。相对起点，gap 由错变对 3 题、由对变错 5 题。已重新计算各条预测的评分，并核对各对照的有序 ID 与参考答案；该指标不执行真实工具。单种子验证结果仅供探索，其余五臂未完成，不据此判断选位方案优劣。

以下 PowerShell 只读取状态、日志和相关进程；最终汇总存在时会显示其内容：

```powershell
$trial = 'D:\opdistill\experiments\2026-12-28-kl-mechanism\trial'
Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz'
Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $trial 'manager-status.json')
Get-ChildItem -LiteralPath $trial -Recurse -File |
  Where-Object { $_.Name -in @('status.json', 'progress.json') } |
  ForEach-Object {
    $_.FullName
    Get-Content -Raw -Encoding UTF8 -LiteralPath $_.FullName
  }
Get-ChildItem -LiteralPath $trial -File -Filter '*.log' |
  Where-Object { $_.Length -gt 0 } |
  ForEach-Object {
    $_.Name
    Get-Content -Encoding UTF8 -Tail 10 -LiteralPath $_.FullName
  }
Get-CimInstance Win32_Process |
  Where-Object {
    $_.ProcessId -ne $PID -and
      $_.Name -in @('python.exe', 'pythonw.exe', 'powershell.exe') -and
      $_.CommandLine -match 'kl.mechanism|watch.manager.exit'
  } |
  Select-Object ProcessId, ParentProcessId, Name
'STOP present: ' + (Test-Path -LiteralPath (Join-Path $trial 'STOP'))
$final = Join-Path $trial 'summary\final\summary.json'
if (Test-Path -LiteralPath $final) {
  Get-Content -Raw -Encoding UTF8 -LiteralPath $final
} else {
  'Final summary not yet present'
}
```

### 本机文件地图

| 用途 | 路径 |
|---|---|
| 主仓库 | `C:\Users\86158\Desktop\Degree-design` |
| 执行工作树与解释器 | `D:\opdistill\worktrees\kl-mechanism-trial`、`D:\opdistill\envs\opdistill\python.exe` |
| HF_HOME 与数据 | `D:\opdistill\hf-cache`、`D:\opdistill\data\xlam_function_calling_60k.json` |
| 原矩阵 | `D:\opdistill\experiments\2026-12-27-init-divergence-grid` 下 `plan-ready.json`、`cohort.json`、`summary/summary.json`、`summary/2026-12-28-验证矩阵复核.md` |
| 差额路由实验根目录 | `D:\opdistill\experiments\2026-12-28-kl-mechanism`，下文旧实验相对路径均基于此目录 |
| 配对统计 | `研究设计.md`、`paired/analyze.py`、`paired/results.json`、`paired/结果表.md` |
| 固定前缀诊断 | `probe/机制诊断总简报.md`、`probe/actual_k_analysis.json`、`probe/validation_diagnostic/common99.json`、`probe/validation_diagnostic/robustness.json` |
| 已完成的六臂实验 | `trial/runs`、`trial/evaluations`、`trial/summary/<起点>-<方案>/summary.md` 和同目录 JSON。最终看 `trial/summary/final/summary.md`、`summary.json` 和离线恢复状态 |
| 固定权重实验 | `D:\opdistill\experiments\2026-12-28-fixed-alpha-kl`，执行工作树 `D:\opdistill\worktrees\fixed-alpha-kl`；实时状态以该目录的管理状态和原始记录为准 |

## 研究问题与数据边界

毕业设计《基于在线策略蒸馏的大语言模型后训练方法研究》以单轮 Function Calling 为实验场景，研究师生分布状态如何影响散度选择。开题 3.2 研究位置和散度联合选择，3.3 研究有限反馈，3.4 连接固定前缀回放与独立闭环训练。本轮主要推进 3.2。全词表选位未节省教师反馈，3.3 与部分错误调用中的成分级保护仍待独立验证。

旧 TEST512 在 `D:\opdistill\experiments\2026-12-26-sft64-test512\focused`，26 主项完成，另有 8 项历史辅助。低重复筛选的 xLAM 内部测试与本轮验证无 ID 交集。旧 TEST512 上 SFT64 的采样逆 KL 比续训 SFT 多对 13 题（353 比 340，双侧精确 McNemar p=0.0725）；相同适配器在本轮验证少对 6 题（98 比 104）。两批样本筛选不同，结论对样本敏感。旧 Week9 的 32 步、每步 16 个位置和新 256 步全响应实验不能直接比较归因。不得用 TEST512 选择方法、阈值或训练样本。

## 4×5 验证结果已复核

0.6B 学生四个起点分别用 32、64、128、256 个样本训练 LoRA，训练池嵌套、各自洗牌，样本数和更新步数同时变化。教师为经 SFT 的 4B 模型。16 项新训加 4 项已核验的历史权重（64、256 两起点的采样逆 KL 与续训 SFT）。24 份结果已逐题核验有序 ID、参考答案与严格联合评分。每列同一批 128 题，表内为答对题数。

| 起点 | 训练前 | 续训 SFT | 正向 FKL | 逆向 RKL | JS | 采样逆 KL | FKL−RKL |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | 101 | 105 | 105 | 95 | 104 | 89 | +10 |
| 64 | 104 | 104 | 102 | 99 | 102 | 98 | +3 |
| 128 | 106 | 108 | 103 | 99 | 104 | 99 | +4 |
| 256 | 108 | 103 | 106 | 104 | 102 | 102 | +2 |

**主要差别来自少退化。** 32 档 FKL 纠正 7 题、退化 3 题，RKL 纠正 4 题、退化 10 题。净优势 10 题中 3 题来自多纠正，7 题来自少退化。256 档两者分别为 3/5 和 1/5。四档差距没有单调下降。FKL 四档均优于 RKL，但只有 32 档超过自己的起点。

32 档仅 FKL 对与仅 RKL 对为 11 比 1，双侧精确 McNemar p≈0.00635；256 档 6 比 4，p≈0.754。按同题直接比较两端差距，(10−2)/128=6.25 个百分点，配对 bootstrap 20,000 次的 95% 区间约 [0.78, 12.50] 个百分点。只有 13 题对差中差有非零贡献。作为敏感性分析，去掉涉及 UK/GB 严格匹配差异的 7490 号题后，差距为 4.72 个百分点。原始评分保留。以上为事后分析，单训练种子、未调整多重比较，区间只反映题目抽样。

## 机制证据的边界

固定前缀探针取原训练集 256 题的前 64 题，共 3,320 个因果移位后的参考位置，包含结束与尾部标记。教师为 SFT 4B，学生为 0.6B 的两个初始适配器。按题等权，32 初始化的 FKL/RKL 为 0.0484/0.0609，256 初始化为 0.0313/0.0566。师生首选不同占 1.36%/1.12%，教师首选概率 p≥0.5 且学生对应概率 q<p/10 占 0.641%/0.386%。按位置直接计数，后文 s>0 分别为 41/3320、32/3320。两种汇总不可混用。

在独立 logits 上做无穷小梯度下降，参考答案负对数似然的一阶改善系数为 (Q−onehot_y)·g，g 是蒸馏损失的 logits 梯度。32 的 F/R 为 0.01313/0.01076，256 为 0.00982/0.01277。每个起点内 F−R 的 95% 区间均跨零，但两起点的配对差中差为 0.00532，按题 bootstrap 一万次的 95% 区间为 [0.00188, 0.00910]。这只描述固定前缀的局部变化，无法直接推断共享参数更新后的生成准确率。

探索性验证探针覆盖 128 题、6,207 个参考位置。两个起点都答对的 99 题中，32 初始化经 FKL 丢 2 题，RKL 丢 8 题，前者全部包含在后者中。仅 RKL 丢失的 6 题中只有 2 题出现 s>0，另外 91 题中有 3 题出现。共同答对组中，32 和 256 的正分位置分别有 5/6 和 4/5 的教师首选不同于参考词。参考词可能存在等价写法。应警惕放大教师错误。旧探针按前 25% 覆盖所有正分属于定义带来的结果，改看实际 k。尚缺训练后适配器在相同前缀上的回放证据。

## 六臂实验究竟检验什么

令 P、Q 为教师、学生在同一学生轨迹上的全词表分布，t 为教师首选，p=P[t]，q=Q[t]，F=KL(P‖Q)，R=KL(Q‖P)。对应学生 logit 的梯度为 gF=q−p，gR=q(log q−log p−R)。用 [x]₊=max(x,0)，定义 s=min([p−q]₊,[p−q+gR]₊)。分数仅衡量 F 对教师首选的额外提升倾向，不使用参考标签。GGAD 只是候选简称，尚未确认创新性。

路由不反传，平分时稳定排序。每条轨迹有 T 个有效位置，k=min(⌈T/4⌉, 正分位置数)。损失取 wF+(1−w)R 的位置均值。gap 选 s 最高的 k 个位置令 w=1，其余为零。js 从全部位置选 JS 最高的 k 个，采用同样替换。uniform 在每个位置令 w=k/T。k=0 时均退化为 RKL。只在同一条轨迹上匹配 F 权重总量，独立在线运行可能产生不同轨迹和预算。仍计算全词表，不主张节省计算。

实现见 [routed_kl](src/kl_mechanism.py)、[训练入口](scripts/run_kl_mechanism.py)、[管理器](scripts/manage_kl_mechanism.py)、[算法测试](tests/test_kl_mechanism.py) 和 [管理测试](tests/test_kl_mechanism_manager.py)。依次训练并验证 32-gap → 32-uniform → 256-gap → 256-uniform → 32-js → 256-js。固定 256 个训练 ID、128 个验证 ID、seed 42、AdamW、学习率 1e-4，NF4 Qwen3-0.6B 对冻结 4B。在线采样温度 1、top-p 1、top-k 0、上限 128，验证贪心上限 256。沿用原矩阵已验证的 FKL、RKL、SFT 对照。

管理器负责调用 `python -m scripts.run_with_monitor --run ... -- ...`。STOP 在子进程边界生效，可能把失败状态覆盖为 stopped 并抑制退出告警。先查子进程和 stderr。管理锁与排他创建的日志防止重复启动，禁止直接清锁重跑。退出监听不自动恢复。保留现场，最终适配器须配原始底座加载，不能假定存在优化器续训状态。

## 下一位接手者的分析顺序

1. 固定权重十臂完成后，先核对每臂 256 步与 128 个有序验证 ID，按题列出相对起点、SFT、FKL 和 RKL 的纠正与退化。报告监督位置数、梯度和耗时等确有记录的量；不要把旧五臂路由强度统计当作新一轮结果。
2. 比较不同 α 对两个起点相对纯散度端点的净变化，直接估计比例与起点的交互。现有 gap 与 uniform 结果相仿，缺少位置选择有效的证据；不能用一组显著另一组不显著代替交互检验。
3. 回放训练前后适配器，定位首个输出分叉，区分格式、参数值和语义错误，检查模板敏感性。先冻结规则和主指标，再用多个配对种子、另一模型组合与非函数调用任务复核。既有测试结果已知，另留未参与选择的确认集。分别报告训练随机性和题目抽样不确定性。

## 带着问题读论文

- [GKD](https://arxiv.org/abs/2306.13649) 如何区分轨迹来源与散度方向？
- [ToDi](https://arxiv.org/abs/2505.16297) 词表内按概率比处理与跨位置路由有何区别？
- [DrOPD](https://arxiv.org/abs/2610.19572) 在全局 RKL 上追加高 JS 位置 FKL 与本实验替换损失有何区别？js 仅为匹配预算的对照，不能称为原文复现。
- [Entropy-Aware OPD](https://arxiv.org/abs/2603.07079) 高教师熵能否解释同一批位置？
- [CADENCE](https://arxiv.org/abs/2607.16955) 覆盖率调度能否解释初始化差异？
- [SSA](https://arxiv.org/abs/2612.01081) 明确原文选择单位与监督信号，再比较既有实现。以上是阅读索引，正式引用须按项目流程核验。

## 待验证假设

最值得检验的命题是学生初始分布与教师的偏差能否预测散度方向的相对收益。初始化样本数同时改变了能力与训练历史。增加相同训练量、不同初始偏差的对照，并在未参与建模的起点上预测收益。若预测失败，收窄结论。若预测成立但路由无增益，可转为解释性研究，明确报告干预失败。若要主张新方法有效，需进一步与原方法、等预算随机位置、JS、熵及均匀混合公平比较，报告额外成本和失败案例。单种子的小验证集只用于探索。

## 2026-12-28 高损失样本与强学生退化（探索性审计）

假设（待实验验证）：少数师生分歧极大的训练题可能通过更新方向或 AdamW 动量损害原本已掌握的能力。仅用已完成的 13 组（原矩阵四组 FKL/RKL、六组路由及 32/256 的 α=0.50、32 的 α=0.25），每组 256 步，同序单种子。文件见 `D:\opdistill\experiments\2026-12-28-kl-tail-audit`。未读测试集，未干预正在训练的任务。

按各组 loss 降序，前 3、13、26 步分别占损失总和的 13.78%–30.04%、40.58%–52.73%、60.73%–72.24%。前 13 步占裁剪前梯度范数之和的 19.38%–35.24%，按阈值 1 重构后为 12.29%–15.81%。最高 loss 与最大原始梯度范数的前 13 步仅重叠 4–7 步。各组口径均为组内占比，不能等同于参数更新量。

第 19 和 254 步（ID 18928、26576）始终为 loss 前两名，两步均被裁剪，裁剪后两步范数之和约为 2，占比差别主要来自其余 254 步。强学生（256 起点）RKL 的两步原始范数为 27.22、4.90，占全程 15.02%，裁剪后占 2.43%。强学生 FKL 与 RKL 相对初始 108/128 都丢了 5 题，分别纠正 3 和 1 题，分差来自纠正数。两组丢失的题仅有 2 道相同（20641、35582），数量相同不等于退化模式相同。缺少逐步验证、梯度方向及优化器状态，不能断言训练题 18928 和 26576 导致遗忘。

下一步（未启动）：以强学生 RKL 为主、FKL 作对照，预先固定这两题。配对比较正常更新、这两步将梯度张量置零但照常执行优化器步、同阶段另两道被裁剪的普通题作等量置零对照。保持采样流程与步数，记录干预前后及最终的原对题丢失、原错题纠正和参数更新量，多种子复核。动量与权重衰减仍可能造成更新。仅把 loss 减半可能仍触发裁剪，干预未必有效。
