# SSL-DQN Sample Efficiency under High-Dimensional Observations

本项目研究一个受控 GridWorld 设置下，**自监督预训练及其变体是否能提升 DQN 在高维观测下的样本效率**。

环境是真实状态为 64 维 one-hot 的 `8x8` GridWorld，但 agent 训练时看不到真实状态，只能看到冻结随机投影后的 `M` 维观测，`M ∈ {128, 256, 512, 1024}`。核心指标是达到 `90%` success rate 所需的 episode 数，即 `ep90`。

## 最先看哪里

| 内容 | 路径 | 说明 |
|---|---|---|
| 最终展示 PPT | `paper/slides.pdf` | 需要上传，汇报主要图表和结论在这里 |
| PPT 源文件 | `paper/slides.tex` | 需要上传，用于复现/修改 slides |
| 报告 PDF | `paper/main.pdf` | 建议上传，论文式说明 |
| 报告源文件 | `paper/main.tex` | 建议上传 |
| PPT/论文图片 | `paper/fig_*.png`, `paper/figure/*` | 需要上传，slides/main 依赖这些图片 |
| 核心结果汇总 | `paper/key_results_summary.csv` | 需要上传，小文件，汇总核心方法 20 seeds 指标 |
| QGR 逐 seed 精简结果 | `paper/qgr_seed_summary.csv` | 需要上传，替代 232MB 原始 QGR JSON |
| 核心代码 | `rlfinal/` | 需要上传，环境、DQN、SSL、QGR/Bisimulation 实现都在这里 |
| 主 baseline 原始结果 | `results/` | 建议上传，约 9MB，包含 Identity / DQN-only / SSL-DQN / Extra-layer 等主实验 JSON |
| 生成图脚本 | `paper/gen_figs.py`, `rlfinal/analysis/*.py` | 建议上传，用于复现图表 |

如果还需要提交同学 3 版本中整合后的最终展示材料，只建议上传从 `SLAI-RL-Final3_extracted/paper_sdqc/` 挑出的 `slides.pdf/slides.tex`、QGR 说明文档和对应图片，不建议上传整个 `SLAI-RL-Final3_extracted/` 目录。

## 我的主要工作

### 1. 扩展了实验方法

在原有 `identity`、`random_dqn`、`ssl_dqn`、`compress_dqn` 基础上，新增和整理了以下方法：

| 方法 | 代码入口 | 说明 |
|---|---|---|
| `extra_layer_dqn` | `rlfinal/experiments/run_ssl_dqn.py` | DQN-only 多加一层 hidden layer，用于排除“SSL 只是网络更深”的解释 |
| `ssl_q_feedback_dqn` | `rlfinal/experiments/run_ssl_dqn.py` | 将上一时刻 Q-values 拼到 SSL latent，早期探索版本 |
| `bisim_dqn` | `rlfinal/algorithms/bisimulation.py` | Bisimulation/DBC 风格的 invariant representation 实验 |
| `sdqc_*` variants | `rlfinal/algorithms/sdqc.py` | Q-supervised contrastive representation 系列实验 |
| `sdqc_bellman_init_lr3e4_c01_dqn` | `rlfinal/experiments/run_ssl_dqn.py` | 最终展示采用的方法，在 PPT 中命名为 **QGR-DQN** |

最终展示重点是 **SSL-DQN vs QGR-DQN**：

```text
QGR-DQN = Q-guided joint pretraining + DQN initialization/fine-tuning
```

它先用 Bellman TD loss 和 Q-supervised contrastive loss 联合预训练 encoder/Q head，再用预训练参数初始化后续 Double DQN。DQN 阶段 encoder 不冻结，会继续被 TD loss 微调。

### 2. 增加了并行训练入口

| 文件 | 作用 |
|---|---|
| `rlfinal/parallel_train.py` | 多进程并行跑实验，支持多 GPU / 多 worker |
| `rlfinal/train.py` | 顺序训练入口，支持新增 pipeline |
| `rlfinal/run_one.py` | 单实验入口，便于 debug |

最终 QGR-DQN 20 seed 实验对应的 pipeline 名称：

```bash
sdqc_bellman_init_lr3e4_c01_dqn
```

### 3. 汇总了最终结果

核心结果已经整理到：

```text
paper/key_results_summary.csv
paper/qgr_seed_summary.csv
```

这些 CSV 是为了 GitHub 上传准备的轻量版本。原始 QGR 20 seed JSON 目录有约 `232MB`，主要体积来自每一步 TD loss / contrastive loss 记录，不建议直接上传。

## 核心实验结果

### DQN-only 对高维随机观测敏感

| Method | M=128 | M=256 | M=512 | M=1024 |
|---|---:|---:|---:|---:|
| DQN-only ep90 | 400 | 400 | 1112 | 2700 |
| DQN-only final SR | 0.90 | 0.80 | 0.70 | 0.30 |

结论：直接使用高维随机投影观测时，DQN 的样本效率和最终成功率都随 `M` 增大明显退化。

### SSL-DQN 稳定提升样本效率

| Method | M=128 | M=256 | M=512 | M=1024 |
|---|---:|---:|---:|---:|
| SSL-DQN ep90 | 362 | 352 | 312 | 320 |
| SSL-DQN final SR | 1.00 | 1.00 | 1.00 | 1.00 |

结论：autoencoder 预训练得到的 64 维 latent 对 DQN 更友好，使训练几乎不随观测维度退化。

### QGR-DQN 进一步加快早期学习

| Method | M=128 | M=256 | M=512 | M=1024 |
|---|---:|---:|---:|---:|
| SSL-DQN ep90 | 362 | 352 | 312 | 320 |
| QGR-DQN ep90 | 338 | 310 | 300 | 295 |

20 seeds 下，QGR-DQN 的平均 ep90 从 SSL-DQN 的 `336.9` 降到 `310.6`。最终 solved rate 与 SSL-DQN 持平，二者最终都能学到成功策略。

### Extra-layer 不能完全解释 SSL 优势

| Method | M=128 | M=256 | M=512 | M=1024 |
|---|---:|---:|---:|---:|
| DQN-only ep90 | 400 | 400 | 1112 | 2700 |
| Extra-layer DQN ep90 | 278 | 342 | 370 | 780 |
| SSL-DQN ep90 | 362 | 352 | 312 | 320 |

Extra-layer DQN 确实优于 DQN-only，但在高维 `M=1024` 下仍明显弱于 SSL-DQN，因此 SSL 的优势不是纯粹由网络更深导致。

## QGR-DQN 方法简述

QGR-DQN 的预训练目标是：

```math
L_QGR = L_TD + λ L_QSupCon
```

Bellman TD target：

```math
y = r + γ(1-d) max_a' Q_target(f_target(o'), a')
```

其中 `d` 是 done 标志，终止状态下 `d=1`，未来价值项被消掉。

Q-supervised contrastive 的直觉：

```text
Q 向量相似的状态 -> latent z 拉近
Q 向量不同的状态 -> latent z 推远
```

Q 相似度权重：

```math
w_ij = exp(-||Q_i - Q_j||_∞ / τ_q)
```

当前实现不是“跑一步 online DQN 再回传一步 encoder”的交替训练，而是：

1. 枚举 GridWorld 全部 `64 × 4 = 256` 个 transition，构造离线数据集。
2. 在 DQN 前联合预训练 encoder 和 Q head。
3. 用预训练参数初始化 Double DQN。
4. DQN 阶段继续 fine-tune encoder 和 Q head。

## 运行方式

安装依赖：

```bash
pip install torch numpy matplotlib pyyaml tqdm
```

单个实验：

```bash
python -m rlfinal.run_one --pipeline ssl_dqn --M 128 --seed 0 --results-dir results
python -m rlfinal.run_one --pipeline sdqc_bellman_init_lr3e4_c01_dqn --M 128 --seed 0 --results-dir results_qgr
```

并行实验：

```bash
python -m rlfinal.parallel_train \
  --pipeline sdqc_bellman_init_lr3e4_c01_dqn \
  --M 128 256 512 1024 \
  --seeds 20 \
  --results-dir results_sdqc_bellman_init_lr3e4_c01_5090_8gpu_seed20 \
  --n-gpus 8 \
  --workers 32
```

生成分析图：

```bash
python -m rlfinal.analysis.plot_curves results analysis_output
python -m rlfinal.analysis.plot_efficiency results analysis_output
```

## GitHub 上传建议

### 必须上传

```text
README.md
.gitignore
rlfinal/
paper/slides.pdf
paper/slides.tex
paper/main.pdf
paper/main.tex
paper/gen_figs.py
paper/fig_*.png
paper/figure/
paper/key_results_summary.csv
paper/qgr_seed_summary.csv
paper_sdqc_final/slides.pdf
paper_sdqc_final/slides.tex
paper_sdqc_final/qgr_explainer.pdf
paper_sdqc_final/qgr_explainer.tex
paper_sdqc_final/fig_sdqc_*.pdf
paper_sdqc_final/figure/six_pipelines_image2_v10_joint_pretrain.png
paper_sdqc_final/figure/qgr_pipeline_row_joint_v2.png
results/
analysis_output/
launch_4gpu.sh
launch_all_2gpu.sh
```

### 不建议上传

这些目录/文件主要是中间实验、smoke test、速度测试、失败版本或超大原始 loss 记录：

```text
results_new_methods_5090_8gpu/
results_new_methods_5090_8gpu_seed5/
results_new_methods_cpu/
results_sdqc_bellman_init_lr3e4_c01_5090_8gpu_seed20/
results_sdqc_bellman_init_lr3e4_c01_5090_8gpu_seed5/
results_sdqc_bellman_init_5090_8gpu_seed5/
results_sdqc_bellman_freeze_5090_8gpu_seed5/
results_sdqc_q_init_5090_8gpu_seed5/
results_*smoke*/
results_speedtest/
results_old/
analysis_output_test/
review/
.claude/
.claude-plugin/
.idea/
__pycache__/
*.pyc
*.aux
*.log
*.out
*.toc
*.snm
*.nav
```

如果确实要保留原始大结果，建议放 GitHub Release、网盘、或者使用 Git LFS，不建议直接 commit 到普通 Git 仓库。

## 项目结构

```text
SLAI-RL-Final2/
├── rlfinal/
│   ├── env/gridworld.py                 # 8x8 GridWorld
│   ├── algorithms/dqn.py                # Double DQN
│   ├── algorithms/ssl_pretrain.py       # Autoencoder SSL
│   ├── algorithms/bisimulation.py       # Bisimulation representation
│   ├── algorithms/sdqc.py               # QGR/SDQC-style representation
│   ├── experiments/run_ssl_dqn.py       # 各 pipeline 运行逻辑
│   ├── parallel_train.py                # 并行训练入口
│   └── analysis/                        # 画图和统计脚本
├── paper/
│   ├── slides.pdf                       # 最终展示 PPT
│   ├── slides.tex
│   ├── main.pdf
│   ├── main.tex
│   ├── key_results_summary.csv
│   ├── qgr_seed_summary.csv
│   └── figure/
├── results/                             # 主实验 JSON，体积可接受
└── analysis_output/                     # 主实验图
```

## 备注

服务器上如果 Git 报 `dubious ownership`，可以执行：

```bash
git config --global --add safe.directory /data/250010005/Project/rl/project/SLAI-RL-Final2
```

然后再 `git status`、`git add`、`git commit`。
