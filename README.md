# 基于在线策略蒸馏的大语言模型后训练方法研究

哈尔滨工业大学本科毕业设计项目。当前开题报告设置三个研究问题：第一项联合设计决策状态的监督位置与位置条件化散度目标；第二项研究保留关键决策 token 和尾部质量的稀疏教师反馈；第三项设计统一测试系统，将同前缀配对回放与独立闭环训练连接起来，追踪结构化调用错误和分项资源成本。毕业论文拟围绕三项研究分别成章。以上均为待实验验证的方案。

## 当前状态

已建立统一参考文献库；截至 2026-10-07，`Papers/references.bib` 含 45 条 BibTeX 条目，新增条目的核验状态仍需逐条复查。开题答辩已通过，正式报告按“决策状态与散度目标的联合方法—稀疏反馈方法—统一测试系统”组织研究内容，尚待导师审阅与实验验证。尾部类别及学生感知支持集均有先行研究，本文的联合方案目前只是待验证假设。

已完成并验收本机 Windows 单 GPU 实验环境 `opdistill`；安装布局、固定依赖和验收方式见下文及环境说明。

已增加单轮 Function Calling 的 SFT 基线试跑实现。开题报告中的候选组合为 Qwen3-0.6B LoRA 学生和冻结的 Qwen3-4B 教师。周报第 6 周记录了量化后的 4B LoRA SFT 可继续运行，但目前未在项目相关目录找到该次运行的配置、日志或检查点，训练完成状态和质量指标尚待核验。当前 4B 配置用于继续基线流程试跑，后续比较 OPD 与 SFT 时仍需受控设计同一 0.6B 学生的 SFT 对照。

## 项目结构

- `configs/`：Windows Conda 基础环境、主依赖及完整 pip 版本锁。
- `scripts/`：环境安装、CUDA Toolkit 编译验收、PyTorch/Qwen3/LoRA/NF4 验收和 SFT 基线试跑入口。
- `src/`、`tests/`：基线数据处理、结构化评测及其测试。
- `docs/`：本机环境与安装验收记录。
- `Papers/`：统一文献库、导读、核验记录及本地论文资料。
- `Interface.md`：安装验收及当前基线相关接口。
- `STAGE.md`：长期进展、决策和后续目标。

## 环境安装与使用

现有机器的 Conda 环境位于 `D:\opdistill\envs\opdistill`。环境、包缓存、Hugging Face 缓存和临时文件均优先放 D 盘，避免 C 盘空间不足。以下命令在 Anaconda Prompt 或已初始化的 Windows PowerShell 5.1 中使用；PowerShell 7 的当前会话兼容设置见环境说明。

```powershell
conda activate opdistill
python scripts/verify_environment.py
```

新机器环境安装规格、官方软件下载源、Toolkit 编译验证命令及完整记录见 [Windows 环境说明](docs/environment-windows.md)。安装器用于创建新环境：

```powershell
powershell -File scripts/setup_windows.ps1 -Root D:\opdistill
```

本机采用 Windows 原生 PyTorch + Transformers + PEFT + bitsandbytes，不包含 vLLM、FlashAttention 或 DeepSpeed。相关 Linux 推理/分布式栈需另行建立与验收。

## 数据、训练、评估与复现

本地数据输入接受 xLAM 格式的 JSON 数组或 JSONL。候选数据集 `Salesforce/xlam-function-calling-60k` 的官方仓库要求接受访问条件：原始文件的匿名 HTTP 请求返回 401，已登录并获得访问权限后可从网页下载。仓库内配置指定官方 `xlam_function_calling_60k.json` 及版本 `26d14ebfe18b1f7b524bd39b404b50af5dc97866`；使用其他数据时必须另建配置，填写真实来源和版本。保留原始文件及校验信息，数据和权重放在 Git 仓库外。

在项目根目录使用已验收的 Windows 环境运行试跑。以下路径是示例，`--data` 必须指向取得授权的真实数据文件，输出目录须为空：

使用训练启动器同时打开可见的只读监控窗口，`--run` 须指向训练的输出目录；`--` 后填写原训练模块和参数：

```powershell
$env:HF_HOME = 'D:\opdistill\hf-cache'
& 'D:\opdistill\envs\opdistill\python.exe' -m scripts.run_with_monitor --run 'D:\opdistill\runs\sft-4b-pilot-001' -- scripts.run_sft_baseline --config configs/sft_baseline_4b_smoke.json --data 'D:\opdistill\data\xlam_function_calling_60k.json' --output 'D:\opdistill\runs\sft-4b-pilot-001'
```

重复 `--run <目录>` 可列出多个运行；串行管理器可增加 `--manager-status <状态JSON路径>` 自动跟随其 `run` 指向的运行，该路径必须与显式 `--run` 之一一致。手动选择历史运行会暂停跟随，可按“跟随当前任务”恢复。管理目录可自动发现其 seed 子目录；可选 `--experiments-root <目录>` 发现已有实验。监控窗口独立于训练，关闭窗口不会停止训练，训练结束后窗口保持打开。对已启动或已完成的运行，可在项目根目录单独执行 `python -m scripts.monitor_training --run <运行目录>` 重新查看。详见 [公共接口](Interface.md)。

默认配置固定了 4B 模型版本、NF4、LoRA、随机种子与 8 个更新步，只适合流程试跑。随机模型及合成数据的 CUDA 流程检查使用仓库外的单独配置。运行生成配置、环境和数据哈希、划分与超长样本记录、训练日志、LoRA adapter、原始预测和指标，详情见 [公共接口](Interface.md)。该流程不执行真实工具；指标是生成文本的结构和与标注的有序精确匹配。正式比较前需固定数据版本、划分、模型版本、预算和评测，并记录干净的代码版本。环境验收中的随机微型 Qwen3 和 NF4 线性层只检查计算栈，不作为模型质量或显存预算结论。

配置 `configs/sft_baseline_06b_paired.json` 在同一批留出样本上比较量化的原始 0.6B 模型和 SFT 后模型，设置 64 个更新步、每步累积 4 个样本，验证最多 16 条、测试最多 64 条。将上述命令的 `--config` 改为该路径，并使用新的空输出目录即可运行。输出包含两组原始预测、各自指标，以及联合精确匹配从错误变正确、正确变错误和保持不变的配对样本计数。该配置为小规模试验，尚需结合实际运行记录解释。

## 文献与协作入口

- [文献导读与项目书引用映射](Papers/README.md)
- [统一 BibTeX 文献库](Papers/references.bib)
- [项目进展与后续目标](STAGE.md)
- [公共接口](Interface.md)
- [开题报告修改与研究方案交接](Papers/OPENING_REPORT_HANDOFF.md)
- [协作与研究规范](AGENTS.md)

`Papers/notes/` 保存文献核验记录。论文原始资料和模板沿用本地保存规则；部分正式报告与答辩输出文件已纳入版本控制，具体以 Git 跟踪状态为准。

## 4B 教师 SFT 试验

`configs/sft_teacher_4b_paired.json` 固定 Qwen3-4B 版本，以 NF4 和 LoRA 训练 64 个更新步；在同一批最多 32 条验证样本上记录原始模型与重载保存的 adapter 后模型的生成结果，验证损失最多使用其中 16 条。测试集不用于此阶段的生成评估。运行方式与前述 SFT 命令相同，替换配置并指定新的空输出目录。该结果用于教师非退化检查，不代表泛化提升。

运行中 `progress.json` 是实时更新的标准 JSON，包含阶段、步数、损失、梯度和显存；完成时还生成 `train_history.json`、`base_predictions.json` 和 `predictions.json` 数组，保留原有 JSONL。失败时进度文件记录错误。

## 在线蒸馏试跑

`python -m scripts.run_with_monitor --run <空输出目录> -- scripts.run_opd_pilot --config configs/opd_pilot_06b_4b.json --data <数据文件> --adapter <已完成的0.6B SFT adapter目录> --baseline <对应SFT运行目录> --teacher-run <已完成的4B教师SFT运行目录> --output <空输出目录>`。在 CUDA BF16 环境中使用；输入、模型及 teacher adapter 均须可访问。教师运行必须通过完成状态、64步有限训练、保存后重载、32条验证集配对结果不退化等检查，否则停止。学生控制组与 OPD 从相同已保存 SFT adapter、相同训练 ID 和优化步数开始；两组训练均禁用 dropout，监督 token 预算不相同。评估使用从验证集确定性选出的16条，排除已有学生与教师验证 ID，不使用测试集；先在同一批样本上重评起始学生。生成的工具调用仅作为文本解析，绝不执行。

试跑输出为仓库外的空目录，`progress.json` 在每步或每条评测后原子更新；`status.json` 标示完成或失败。`selection.json`、`provenance.json`、各分支 `trajectories.json`、`predictions.json`、`metrics.json` 和 adapter 可用于追溯；中途失败可能留下不完整记录。已执行的师生试跑和散度目标对照见 STAGE.md。

配置 `configs/opd_validation_06b_4b.json` 将每组更新步数设为 16、rollout 上限设为 128，并在同一验证选择顺序中跳过前 16 个合格样本后选取 64 条；此配置用于后续验证，实际结果以运行记录为准。

### 预先声明的留出比较配置

`configs/opd_06b_4b_heldout.json` 是待验证的有界比较方案，不表示实验已经执行：固定划分种子 42 和评测洗牌种子 45，在测试划分排除学生基线清单中已读取的 64 条测试 ID，再按既有完整样本长度过滤选取 96 条；不按模型输出筛选。三次运行分别追加 `--trial-seed 42`、`--trial-seed 43`、`--trial-seed 44`，各用新的空输出目录；这改变训练样本顺序和 OPD 采样种子，但不改变划分和评测 ID。同一次运行中 OPD 与继续 SFT 共用 16 条训练样本和 16 次更新，起始学生及两个分支均在相同测试样本独立生成，禁止将其解释为等 token 预算。128 token rollout 上限已根据验证运行的训练轨迹预先固定；该配置本身不会启动实验。


可选配置 `configs/opd_matched_tokens_validation_06b_4b.json` 在 32 次更新中按配对样本对齐 OPD 与续训 SFT 的监督 token 数，使用 128 token rollout 上限及偏移 80 后的 64 条验证样本；该配置尚待实际运行。完整上下文不变，随机位置子采样在各轨迹内无偏，但不等同于匹配轨迹长度或计算成本。

`configs/opd_matched_tokens_heldout_06b_4b.json` 是后续待确认的同数据集留出对照配置，尚未选取新测试样本或运行。32 步验证完成并锁定方案后，调用上述 OPD 入口时须追加 `--exclude-test-run D:\opdistill\experiments\opd_heldout_36da947_seed42`，并分别以 `--trial-seed 42`、`43`、`44` 和各自空输出目录运行；参数可重复传入，以排除其他已完成测试运行。该配置锁定此前 96 条测试样本的来源文件哈希，还排除学生基线用过的 64 条；三次使用同一评测顺序。它是 xLAM 内未用样本，不是外部基准，模型预训练数据是否包含相关内容未知。仅完成验证及方案确认后才应使用测试集，结果和配置的边界见 [公共接口](Interface.md)。

后续若需在已完成的等 token 测试运行相同样本上比较冻结教师，可使用 `python -m scripts.evaluate_opd_teacher --run <已完成运行目录> --data <原数据文件> --teacher-run <原教师运行目录> --output <新空目录> --seed 42`。该入口严格使用原运行已锁定的样本与评测生成设置，保存教师预测和逐条配对指标；其输出仍是结构化精确匹配，不执行工具。入口尚未进行真实模型验收，不会自行选取测试样本。


## 散度对照

OPD 配置可选择 `reverse_kl`、`forward_kl`、`js` 或 `mixed_kl`；后三项对应 `configs/divergence_*_matched_06b_4b.json`，仅改变目标和显式混合权重。固定权重双向 KL 混合和单散度对照用于设计与消融；已有历史训练记录见 [STAGE.md](STAGE.md)，混合比例与初始化的关系仍待验证。CPU 数值及梯度检查：`python -m pytest tests/test_divergence.py tests/test_opd.py`；真实模型训练仍需已验收的 CUDA 环境；每个目标及每个种子通过 `--output` 指向不同的空目录，避免覆盖已有结果。

另可设置 `divergence` 为 `ssa` 或 `sampled_reverse_kl`，比较采样梯度估计下的学生决策保护；`ssa_tau` 默认 1.0。两者使用完整 rollout 响应位置，不能启用 `match_supervised_tokens`。SSA 以整条工具调用的 `joint_match` 作为门控，部分错误轨迹的成分级保护及训练效果均待验证。公式和日志接口见 [Interface.md](Interface.md)。

初始化规模与蒸馏目标的固定验证矩阵使用 `scripts.run_init_grid`；计划、复用条件、训练和评估接口见 [Interface.md](Interface.md)。尚未执行的分支不计为实验结果。

`divergence="opdvr"` 可选择 OPDVR 的采样目标，使用完整响应及整条工具调用严格匹配门控；适配方式和日志见 [Interface.md](Interface.md)，效果待实验验证。

### 固定前缀散度诊断

`python -m scripts.analyze_opd_divergence --run <已完成的16轨迹运行目录> --teacher-run <教师运行目录> --student-adapter <起始学生adapter目录> --output <新空目录> [--date YYYY-MM-DD]` 在相同历史轨迹上重放冻结师生，比较四种全词表目标对学生 logits 的梯度。默认日期为中国标准时间当前日期；输出严格 JSON，保留来源哈希和逐位置数据。该诊断不执行训练，轨迹内位置相关，不能据此推断下游收益。

固定监督位置的小规模散度对照使用 `configs/2026-11-29-fixed-quota-reverse_kl-pilot.json` 与 `configs/2026-11-29-fixed-quota-mixed_kl-pilot.json`：每步各选 16 个监督位置、16 步；当轨迹或标签不足 16 个时试验失败并保留记录。对照需明确排除先前使用的测试样本，记录每组实际配额与轨迹；等监督位置并不等于等计算。
# KL 差额路由候选试验

独立预注册入口 `scripts.manage_kl_mechanism` 比较差额选位、同量 JS 选位和同量均匀混合；输入输出与停止方式见 [Interface.md](Interface.md)。六臂单种子验证已完成：按 gap、uniform、js 顺序，32 起点为 99、98、99 题，256 起点为 104、103、102 题，分母均为 128；gap 相对 uniform 两种起点各净多 1 题，尚无充分证据说明位置选择有效。原管理器的失败记录和后续离线恢复记录均予保留，详见 [研究交接](KL_RESEARCH_HANDOFF.md)。

新一轮使用固定前向 KL 权重，检查混合比例与初始化的关系，使用 `scripts.manage_fixed_kl`，配对两个起点并复用原矩阵的纯散度端点；完整接口和准备、执行命令见 [Interface.md](Interface.md)。根目录为 `D:\opdistill\experiments\2026-12-28-fixed-alpha-kl`。2026-12-28 21:15:20（UTC+08:00）只读快照显示首臂 `32-fixed_050` 的第 1 次训练尝试正在运行，尚无汇总；此后以该目录的 `manager-status.json` 为准，勿重复启动。单种子验证曲线仅供探索，不在测试集选择混合比例。
