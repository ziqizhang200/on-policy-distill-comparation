# 公共接口

## 环境安装与验收 CLI

下表描述环境安装与验收接口。单轮 SFT 基线接口见下文；在线蒸馏及统一测试系统接口尚待设计。

| 接口 | 输入 | 输出与失败行为 |
| --- | --- | --- |
| `scripts/setup_windows.ps1 [-Root D:\opdistill]` | 根目录；已可用的 Conda、NVIDIA 驱动 | 在 `<Root>\envs\opdistill` 创建环境、设置作用域缓存、安装锁定依赖并验收；环境已存在或命令失败时抛错停止 |
| `python scripts/verify_environment.py [--output <路径>]` | 已激活的 opdistill；至少一块支持 BF16 的 CUDA GPU | stdout 输出 JSON；可选写出 UTF-8 JSON；依赖冲突、CUDA、数值/梯度或参数更新检查失败时非零退出 |
| `scripts/verify_cuda_toolkit.ps1 [-BuildDirectory D:\opdistill\tmp]` | CUDA 12.4 的 nvcc、VS C++ 工具及 sm_89 GPU | 在指定目录产生临时二进制，编译并运行32元素加法内核；失败时抛错停止 |

环境验收 JSON 包括 `status`、`scope`、`python`、`python_executable`、`platform`、`cudnn`、`gpu`、`gpu_memory_bytes`、`torch_cuda_runtime`、`nf4_linear_forward_input_backward`、`bf16`、`cuda_matmul_backward`、`random_qwen3_lora_optimizer_step`、`qwen3_logits_shape`、`qwen3_loss`、`pip_check` 和 `packages`。其中随机 Qwen3 输入为 int64 `[2,16]` token IDs，logits 为 BF16 `[2,16,256]`；模型随机初始化且不下载权重，LoRA 可训练参数必须有有限梯度且 optimizer step 后至少一项更新。另外检查 bitsandbytes NF4 Linear4bit 的 BF16 输入 `[2,64]` 到输出 `[2,32]` 的前向和输入梯度有限且非零。该 JSON 仅用于环境验收，不是正式实验结果格式。

## 训练监控 CLI

`python -m scripts.run_with_monitor --run <输出或管理目录> [--run <另一目录> ...] [--experiments-root <实验根目录>] -- <训练模块> <原训练参数>` 独立启动监控窗口，并在前台以当前 Python 运行指定模块，返回训练进程退出码；监控 `--run` 须覆盖实际训练输出目录。可选 `--manager-status <状态JSON路径>` 透传到窗口：当管理器状态为 running 且 `run` 属于显式指定的 `--run` 集合时跟随该目录；手动选择历史目录暂停跟随，可通过按钮恢复，读取失败或未授权路径仅提示而不切换。窗口显示当前阶段进度，已完成轮次数以显式指定的运行目录数为分母。窗口在训练结束后保持打开。已有运行可使用 `python -m scripts.monitor_training --run <运行或管理目录> [--run <另一目录> ...] [--experiments-root <实验根目录>]` 独立打开监控；单独监控时 `--run` 与 `--experiments-root` 至少提供一项。管理目录自动发现 `seed*` 子目录，输出目录尚不存在时可先指定。窗口每两秒刷新状态和进度，从分支 `trajectories.json` 的 `step`、`loss` 或 SFT `train_history.json` 读取已有训练曲线；暂缺或不完整的记录不代表训练完成。监控只读取数据，关闭窗口不影响训练，可针对已完成目录重新打开。

## 单轮 Function Calling SFT 基线

在仓库根目录使用 `python -m scripts.run_sft_baseline --config <JSON 配置> --data <JSON 或 JSONL> --output <空目录>`。运行要求支持 BF16 的 CUDA GPU、可加载指定版本的 Qwen 模型与 tokenizer，并使用现有 Windows 依赖环境。目录已经存在且非空时拒绝覆盖；失败的运行可能留下部分记录，重试需使用新的空目录。

`configs/sft_baseline_4b_smoke.json` 包含 `model_id`、`model_revision`、`dataset_source`、`dataset_revision`、`seed`、`validation_fraction`、`test_fraction`、`max_length`、`max_steps`、`gradient_accumulation_steps`、`learning_rate`、`lora_rank`、`lora_alpha`、`lora_dropout`、`lora_targets`、`quantization`、`gradient_checkpointing`、`max_validation_samples`、`max_eval_samples` 和 `max_new_tokens`。该配置指定官方 xLAM-60k 原始 JSON 及版本 `26d14ebfe18b1f7b524bd39b404b50af5dc97866`，8 步和有限样本数仅用于流程试跑。随机模型和合成数据使用仓库外的单独配置。使用其他数据时需另建配置，记录真实来源和版本，正式运行前应根据实验设计确定预算。

原始行包括 `id`（可省略）、`query`、`tools`、`answers`。`tools` 和 `answers` 可以是 JSON 字符串或对应数组；支持单个或多个有序调用。数据模块 `read_rows(path)` 返回原始行，`prepare_splits(rows, *, seed, validation_fraction, test_fraction)` 返回划分字典和统计清单。规范化行包含 `id`、`query`、OpenAI 风格 `tools`、有序 `calls`，每个调用包含 `name` 与对象形式的 `arguments`。不符合处理要求的行和完全重复行被计数，统计清单保留排除原因。

xLAM 的参数类型支持简单类型、`optional` 修饰及安全解析的嵌套 List、Dict、Tuple、Union、Optional。解析不执行类型表达式；Callable、set 等不支持的类型使所在行被排除并计数。显式 `required` 布尔值决定参数是否必需，没有声明时不推断必需。只有与转换后类型兼容且可序列化的显式默认值会保留，不兼容的默认值被省略并在 `normalization_diagnostics_valid_rows` 中计数；类型文本中声明默认值也计数，但不推断其值。

划分将规范化 query 相同或完整工具集合签名相同的行放进同一连通分组，分组少于三个时报错。大于两个留出集目标大小的组优先放入训练集，同时保证三个划分各有分组。实际分组大小可能使比例偏离配置，清单保留实际分组数、最大组大小和样本计数；此规则未检测语义近重复，单个工具仍可出现在不同划分。各划分使用独立的固定种子顺序，仅检查满足试跑数量所需的样本，训练最多选 `max_steps * gradient_accumulation_steps` 条，验证和测试分别使用各自的样本上限。检查到的超长完整样本被排除而非截断，清单 `tokenization` 按划分记录总数、已检查数、保留及超长 ID、未检查数；训练、验证或测试集检查后为空时停止。训练标签对输入提示设为 `-100`，仅对 assistant 响应计算损失。

`score_output(text, sample)` 接受由完整 `<tool_call>...</tool_call>` 块组成的文本，返回 `structure_valid`、`function_name_match`、`arguments_match` 和 `joint_match` 布尔值。名称和参数分别按调用顺序精确比较，联合匹配要求两者均匹配；全空白文本仅在目标调用为空时视作有效的空调用序列。格式检查验证调用块及 JSON 对象结构，不验证函数是否属于工具列表、参数是否符合工具 schema、工具执行结果或参数语义正确性，也未实现 BFCL 官方评测。

成功运行的输出目录包含 `status.json`、`config.json`、`provenance.json`、`split_manifest.json`、`train_log.jsonl`、`adapter/`、`predictions.jsonl` 和 `metrics.json`。`status.json` 在开始时记录 `incomplete`，所有步骤成功后更新为 `complete`。其中 provenance 记录 Git commit 与 dirty 状态、输入输出路径、工作目录、命令参数、数据 SHA-256、Python、平台、GPU、CUDA 及依赖版本，配置文件记录预算和模型版本。日志记录更新步、损失、梯度范数与耗时；预测逐行保存原始输出、目标、各项布尔分数、生成 token 数、是否到达 EOS 及是否达到 token 上限；metrics 汇总验证损失、评测分子/分母/比例、峰值显存与耗时。dirty 状态不包含代码差异，正式结果应从已提交且可追溯的代码运行。

可选配置 `evaluate_base_model` 为布尔值，缺省为 `false`。设为 `true` 时，训练前禁用 LoRA adapter，对同一组测试样本按相同生成参数评测原始量化模型，记录 `base_predictions.jsonl`；训练后重新加载保存的 adapter 并生成 `predictions.jsonl`。`metrics.json` 的 `base_metrics` 汇总原始模型指标，`paired_joint` 给出联合精确匹配的 `improved`、`regressed`、`unchanged_correct`、`unchanged_incorrect`、`unchanged` 和 `denominator`；逐条比较前检查 ID 和目标调用一致。`validation` 仍为 SFT 后 teacher-forced 损失，配对模式下耗时和显存峰值包含训练前的原始模型评测。配置 `configs/sft_baseline_06b_paired.json` 设定 0.6B、64 更新步、累积 4、最多 16 条验证和 64 条测试样本。

### 4B 教师 SFT 与标准 JSON

`configs/sft_teacher_4b_paired.json` 固定原始 Qwen3-4B 及 xLAM 版本，使用 NF4、64 个更新步、每步累积 4 个样本。`generation_eval_split` 默认为 `test` 以保持旧配置兼容；设为 `validation` 时，从同一验证划分选择固定顺序的 `max_eval_samples` 条进行训练前后配对生成，损失评估仍最多使用 `max_validation_samples` 条，测试集不被编码用于生成评估。4B 验证配置必须开启 `evaluate_base_model`。

`progress.json` 通过同目录临时文件原子替换，严格禁止 NaN/Inf；记录 UTC 时间、阶段、完成状态、训练步、最近损失与梯度、当前和峰值显存，以及失败信息。`train_history.json`、`base_predictions.json`、`predictions.json` 是完成阶段写出的标准 JSON 数组，原 JSONL 同时保留。`metrics.json` 记录生成划分和 `adapter_reloaded`，后者表示从保存目录重载后才生成评估结果。

## 在线蒸馏配对试跑

`python -m scripts.run_opd_pilot --config <JSON> --data <数据> --adapter <学生SFT adapter> --baseline <学生SFT运行目录> --teacher-run <教师SFT运行目录> --output <空目录>`。固定配置分别记录教师、学生的模型及修订，数据版本，学习率、步数、长度限制、生成上限和种子。教师运行必须已完成64步、训练历史有限、保存 adapter 重载、验证集32条配对且联合精确匹配未下降；还核对 clean Git、数据哈希、配置、验证预测与重建数据。学生 adapter 与指定基线运行文件逐项哈希一致。输入不满足条件时停止，状态记录失败。

训练集排除学生和教师原SFT训练ID后按种子选取4条，两分支共享完整样本和提示长度过滤、起始adapter、优化器、步数与学习率，均以 eval 模式启用梯度以关闭 dropout；监督 token 数分别记录。评估集从验证集排除学生和教师已有验证ID，再确定性选择16条，评估前重载原学生 adapter，并在两组训练后分别重载保存的 adapter；生成采用既有贪心评估及独立的256 token上限。不使用测试集，不执行工具。

在线轨迹按学生当前策略采样，`temperature=1`、`top_k=0`、`top_p=1`，rollout 上限与评估上限分开。每条轨迹记录完整提示 ID 和哈希、生成 ID、预测位置及动作的师生 log probability、解析得分、loss 和梯度；EOS 在生成时出现则包含在监督位置内。对长度为 P 的提示和 T 个动作，位置为 `[P-1, P+T-2]`，目标为各位置全词表 `KL(student || teacher)` 的 FP32 均值；教师冻结。首步使用真实轨迹分别对师生验证定长替换目标及后续 token 后的因果不变性，并比较批量和单独选择的位置；固定形状检查失败时停止。截短前缀引起的 logits 与概率偏差作为诊断记录，不单独作为失败条件；实际 BF16 差异与显存消耗仍待测。

输出包括原子更新的严格 JSON `progress.json`、`status.json`、`selection.json`、`provenance.json`、`teacher_gate.json`、`starting_predictions.json` 及 `starting_metrics.json`，以及分支目录下的 `trajectories.json`、`training_metrics.json`、`adapter/`、`predictions.json` 和 `metrics.json`。进度在每步训练和每条评估后更新；失败时保留已有文件并写失败状态，重试须使用新目录。训练及评估分别记录耗时与 CUDA 峰值，评测结果含分子和分母以及相对起始学生的配对计数。已执行的试跑及散度目标对照范围以 STAGE.md 的实验记录为准。

`eval_offset` 为可选非负整数，默认 0；在验证集固定洗牌并排除已有验证 ID 与长度不合格样本之后，跳过前 N 个合格样本，再选取 `eval_samples` 个。`selection.json` 记录偏移值和跳过的 ID；不访问测试集。

### 可选留出集及独立试验种子

OPD 配置 `eval_split` 可为 `validation`（缺省，保持原行为）或 `test`；`eval_seed` 缺省为划分 `seed + 3`，固定评测候选顺序。测试模式从学生基线 `split_manifest.json` 的 `tokenization.test.kept_ids` 排除已读取 ID，拒绝空、重复或不属于重建测试划分的排除清单；可用 `expected_prior_test_count` 检查清单数目。验证模式仍排除学生和教师已使用的验证 ID。评测只检查原有完整样本 `max_length`，训练另检查 `max_prompt_tokens`；两者均不按模型结果筛选。`eval_offset` 同样对选择的评测划分生效。

CLI 可选 `--trial-seed <非负整数>`，覆盖配置中的 `trial_seed`；未指定时回退到划分 `seed`。试验种子控制训练 ID 洗牌与训练阶段采样，不改变 `prepare_splits` 使用的划分种子或评测洗牌种子。实际配置写入 `config.json`；`selection.json` 记录划分、试验和评测种子、评测划分、排除及选中 ID。每次运行均独立重新生成起始学生预测，不复用跨运行结果。`configs/opd_06b_4b_heldout.json` 声明 96 个新测试 ID、预期排除 64 个旧 ID、16 次更新及 128 token rollout；试验种子 42/43/44 分别使用独立输出目录。

测试模式可重复传入 `--exclude-test-run <已完成运行目录>`。每个来源均核对完成状态、师生模型和数据标识及修订、划分参数、数据 SHA-256、学生基线划分清单 SHA-256、干净代码来源、测试 ID 唯一性及其所属划分，并校验起始、OPD 和继续 SFT 三组预测 ID 与清单一致。所有来源 ID 取并集并排除；`selection.json` 记录各来源路径及状态、配置、来源、选择文件哈希和 ID。配置 `require_test_exclusions` 可要求至少一个来源，`required_test_selection_sha256` 可要求特定选择清单。`configs/opd_matched_tokens_heldout_06b_4b.json` 锁定先前 seed 42 的 96 条选择清单；三个已完成种子的评测 ID 在准备时核对一致，另排除基线 64 条。该方案为待确认的 32 步、64 条同数据集未用测试样本，评测种子 45、偏移 0、试验种子 42/43/44；未运行或选择新测试 ID，预训练污染未知，不能称作外部基准。


### OPD 可选等监督 token 模式

`match_supervised_tokens` 为布尔值，默认 `false`。启用时，每个样本以生成 token 数（含 EOS）与 SFT 移位后有效标签数的较小值作为配额，使用由 trial seed、更新步与分支经 SHA-256 派生的独立 Python 随机数流无放回均匀抽取位置；输入上下文保持完整。OPD 先运行并记录 `matching.json`，SFT 以相同顺序和初始 adapter 校验并重放配额。该文件及各分支实时 `trajectories.json` 保存原始数量、配额和选中位置：OPD 为从零起算的生成动作索引，SFT 为未移位的标签索引。`training_metrics.json` 的 `target_tokens` 是实际计入损失的位置数；代码校验逐步及总数一致。此控制不匹配计算量或上下文长度。

### 冻结教师的固定样本比较

`python -m scripts.evaluate_opd_teacher --run <已完成等 token 测试运行> --data <原数据文件> --teacher-run <原教师运行> --output <空目录> --seed <非负整数>` 只重建来源运行 `selection.json` 已锁定的测试 ID，不另选样本。它检查来源完成状态、数据哈希、模型与教师 adapter 哈希、各分支 ID 和目标对齐及评分可复现；重新划分后再核对 ID 和目标。师生 tokenizer 及固定版本生成默认设置须一致；使用与学生相同的 `evaluate_generation`，显式 `do_sample=False` 和原运行 `max_new_tokens`。输出严格 JSON 的状态、进度、来源及哈希、教师逐条预测、分项指标、相对三个学生分支的配对计数、耗时和 CUDA 峰值；失败保留已有记录。此入口尚未真实模型验收，精确匹配不代表工具执行或语义正确性。


### 全词表散度目标

`student_teacher_divergence(student_logits, teacher_logits, *, divergence="reverse_kl", forward_weight=0.5)` 输入相同非空 `[T,V]` 有限 logits，FP32 温度 1 计算并按位置平均；教师 logits 停梯度。`reverse_kl` 为 KL(学生||教师)，`forward_kl` 为 KL(教师||学生)，`js` 为两分布对等混合的标准 Jensen–Shannon 散度，`mixed_kl` 为 `forward_weight * forward_kl + (1-forward_weight) * reverse_kl`，权重须有限且在 [0,1]。旧 `student_teacher_kl` 保持反向 KL。OPD JSON 可选 `divergence` 和 `forward_weight`，缺省分别为 `reverse_kl`、0.5；有效值写入运行配置和 OPD 训练指标。四种全词表目标之间切换时，位置选择、轨迹、归一化范围及 SFT 控制保持不变。

### 采样目标与学生决策保护

采样目标使用配置 `divergence="ssa"` 或 `"sampled_reverse_kl"`，`ssa_tau` 默认 1.0。二者对学生采样响应的全部位置计算，拒绝启用 `match_supervised_tokens`；采样参数为 temperature=1、top_k=0、top_p=1。令 δ=log πS(y_t)−log πT(y_t)，以整条工具调用的 `joint_match` 为二值门控：仅 SSA 在整条正确且 δ>0 时取 c=τδ/(δ+τ)，其余情况 c=δ。损失为响应位置上 `stopgrad(c)·log πS(y_t)` 的均值；`sampled_reverse_kl` 是相同采样梯度估计的配对对照，与全词表 `reverse_kl` 不同。该迁移依据 Liu 等 [Student Decisions Also Matter in On-Policy Distillation](https://arxiv.org/pdf/2612.01081) 算法 1、式 3–9；按响应长度平均是本项目约定。轨迹日志 `sampled_objective` 记录 `correct`、`conflict_count`、`anchored_count`、`tau` 及逐 token 的 `delta`、`signal`。部分错误轨迹的成分级保护待验证。

`divergence="opdvr"` 按 Lin 等 [OPDVR](https://arxiv.org/abs/2608.24696) 第 4.2—4.3 节采用采样目标：整条响应正确时 c=min(δ,0)，错误时 c=max(δ,0)，同样使用停梯度系数与完整响应位置。项目以工具调用 `joint_match` 替代数学答案正确性，按响应长度取均值；不添加 KL 或 GRPO 项。沿用采样设置且不允许匹配监督 token。日志额外记录 `removed_nonzero_count`，表示被置零的非零项数；效果待实验验证。

### 初始化规模与蒸馏目标矩阵

`python -m scripts.run_init_grid --mode <preflight|train|evaluate|summarize> --plan <已冻结JSON> --output <空目录>` 执行固定计划；训练和评估还需 `--init <32|64|128|256>` 与 `--branch`。训练分支为 `continued_sft`、`forward_kl`、`reverse_kl`、`js`、`sampled_reverse_kl`；评估另支持 `starting`。训练必须通过 `python -m scripts.run_with_monitor --run <输出目录> -- scripts.run_init_grid --mode train ...` 启动。每项独立加载起点，固定 256 个训练样本、seed 42 和完整响应位置；全词表目标按位置平均，采样目标沿用采样动作梯度。教师冻结，每步记录轨迹、损失、梯度及显存，完成后保存 adapter、指标与文件哈希。

计划固定数据、教师、四个初始化的来源与哈希，以及由外部证据核验的训练和验证 ID。入口检查训练与既有训练集不重叠、验证与已有验证集不重叠，验证仅按提示长度筛选；每个起点及最终 adapter 在相同 128 条验证样本上贪心生成，生成上限 256。64/256 的既有采样反向 KL 及对应续训 SFT 仅在数据、ID、配置、起点、教师、轨迹和 adapter 校验通过时复用，仍须在新验证集重新评估。汇总记录各指标、相对起点与续训 SFT 的配对改善和退化、监督 token、训练时间和峰值显存；验证结果仅供开发分析。该矩阵已于 2026-12-28 完成并复核，详见 [研究交接](KL_RESEARCH_HANDOFF.md)。

### 固定前缀散度诊断

`python -m scripts.analyze_opd_divergence --run <已完成源运行> --teacher-run <教师运行> --student-adapter <学生起始adapter> --output <新空目录> [--date YYYY-MM-DD]` 校验源运行与 adapter 哈希，重放固定的 16 条历史训练轨迹及 689 个动作位置。输出逐位置结果、按位置和轨迹汇总、验证记录、来源与状态；A 为教师 Top-32 且 p≥2q，B 为 p≤1e-4、q≥1e-5 且 q≥2p，其中 p、q 分别为教师、学生概率。梯度为单位置损失对学生 logits 的导数；A 负方向、B 正方向计为校正。位置内按 token 次计数，轨迹内位置并非独立。不得覆盖已有输出。

`fixed_supervised_tokens` 可选正整数，须启用 `match_supervised_tokens`。指定后每个训练样本的 OPD 与 SFT 均按原确定性规则选取该数量的监督位置；任一分支可用位置不足时立即失败，不替换样本或截断轨迹。省略时仍使用旧的逐步最小值规则。此固定预算不代表相同计算量。
# KL 路由试验接口

`src.kl_mechanism.routed_kl(student_logits, teacher_logits, *, route)` 接收同形、非空且有限的 `[T,V]` logits；`route` 为 `gap`、`uniform` 或 `js`。返回标量损失及不参与梯度的诊断：长度 T、选中数量 k、各位置差额 s、选中位置、前向 KL 权重和 JS 值。教师参数与路由选择不传播梯度。接口不接收参考答案。JS 和均匀对照在各自轨迹计算相同规则的 k；跨独立轨迹不保证 k 相等。

`python -m scripts.manage_kl_mechanism prepare` 只在干净已提交工作树和指定新目录不存在时创建预注册计划；`execute` 顺序执行预检、六臂训练与逐臂验证，在各臂验证后生成中文摘要和逐题配对记录，全部完成后生成最终摘要。训练通过 `scripts.run_with_monitor` 启动。计划绑定既有队列计划、数据和初始化；只使用既有验证集。指定目录放置 `STOP` 时，当前子进程结束后停止启动后续阶段；已完成及失败记录保留，不自动续跑。`manager.lock` 避免并行管理进程，异常退出产生的遗留锁须核查进程后手动处理。

## 固定权重 KL 比较接口

`src.kl_mechanism.fixed_mixed_kl(student_logits, teacher_logits, *, forward_weight)` 接收同形、非空、有限的 `[T,V]` logits；`forward_weight` 须为 [0,1] 内有限的 Python `int` 或 `float`，不接受 `bool`。令 F 为 `KL(teacher || student)`、R 为 `KL(student || teacher)`，在每个有效响应位置的全词表上以 FP32 计算 `forward_weight * F + (1-forward_weight) * R`，再对位置取均值，教师 logits 停梯度。返回标量损失和 `{'type': 'fixed_mixed_kl', 'forward_weight': α, 'positions': T}`；该目标没有位置路由或选中数量。

`scripts.run_kl_mechanism` 的固定分支 `fixed_010`、`fixed_025`、`fixed_050`、`fixed_075`、`fixed_090` 分别对应前向权重 0.10、0.25、0.50、0.75、0.90；训练与评估仍通过 `--mode`、`--plan`、`--init`、`--branch` 和 `--output` 指定。固定分支仅接受显式列出完整权重映射与对应起点、分支的冻结计划；原六臂计划不能运行这些分支。`config.json`、训练和评估的 `provenance.json`、`training_metrics.json` 与评估 `metrics.json` 均记录 `objective='fixed_mixed_kl'` 和实际 `forward_weight`；每条训练轨迹的 `objective` 记录上述类型、权重和位置数，不填写 `routing`。重载 adapter 时核对权重、配置、轨迹位置、监督 token 数和文件哈希；评估还核对来源与预测。

固定权重管理器在已提交且干净的工作树中使用。`prepare` 要求输出根目录**不存在**且父目录已存在，并固定来源计划和对照文件的哈希；`execute` 使用同一工作树及冻结计划。以下为本轮使用的路径和调用形式；本轮根目录已创建且实验已启动，勿在该目录重复执行：

```powershell
& 'D:\opdistill\envs\opdistill\python.exe' -m scripts.manage_fixed_kl prepare --root 'D:\opdistill\experiments\2026-12-28-fixed-alpha-kl' --source-plan 'D:\opdistill\experiments\2026-12-27-init-divergence-grid\plan-ready.json'
& 'D:\opdistill\envs\opdistill\python.exe' -m scripts.manage_fixed_kl execute --root 'D:\opdistill\experiments\2026-12-28-fixed-alpha-kl'
```

执行顺序为权重 0.50、0.25、0.75、0.10、0.90，每个权重依次运行 32 与 256 起点；每臂 256 步，seed 42，在同一 128 条验证数据上评估，并复用原矩阵的起点、续训 SFT、FKL 与 RKL 对照。训练经 `scripts.run_with_monitor` 启动。根目录 `manager-status.json` 记录管理阶段与状态；`arms/<起点>-<分支>/` 保存各臂合同及状态，`runs/`、`evaluations/` 保存原始训练和评估，`attempts/<起点>-<分支>/<train|evaluate>/<序号>/` 保存尝试记录及日志。`summary/summary.json` 和 `summary.md` 汇总完成状态、指标与相对各对照的配对计数；逐题预测保存在各评估目录，可据此复核每题得失。管理器会检查已完成阶段，保留失败输出，并对识别为暂时性的问题最多尝试两次；在根目录放置 `STOP` 后不再启动下一个子进程。等步数不等于等计算，独立在线轨迹也不保证相同。

本轮冻结代码 `a839e128b645cb1760352d3d5ba9844166173cc1`，执行工作树 `D:\opdistill\worktrees\fixed-alpha-kl`。2026-12-28 21:15:20（UTC+08:00）快照为 `running / train / 32-fixed_050`，第 1 次尝试，尚无汇总；实际状态以 `manager-status.json` 为准。
