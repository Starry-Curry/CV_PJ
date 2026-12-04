# 航拍图像地表覆盖分割

组内进度、完整对照结果和复跑说明见 [项目交接](docs/HANDOFF.md)。

给每个像素预测其他、建筑、水体或树木。模型从随机权重开始训练。课程指定的 SyntheWorld 公布了 24,080 对训练图、6,020 对验证图，分辨率均为 512 × 512。训练、增强、选模型和误差分析都使用这两个官方划分。Kaggle 测试图只在确定检查点后交给独立的推理命令。[课程数据卡](https://huggingface.co/datasets/emiliiia/SyntheWorld-Ground-Cover-4Class)

**课程与原赛的训练数据条款存在差异。** 课程指定使用 SyntheWorld 并禁止预训练。课程链接指向的 Duality AI + Lunate AI 公开原赛，其 Data 页 FAQ 将外部训练数据限定为用 FalconEditor、FalconCloud 或 Vibe Sim 创建的数据。仓库按课程要求训练，可在本地导出原赛格式。把 SyntheWorld 的结果上传公开榜之前，请由助教确认适用口径。[原赛数据说明](https://www.kaggle.com/competitions/ground-cover-segmentation-challenge-by-duality-ai-lunate-ai/data) · [原赛评分与格式](https://www.kaggle.com/competitions/ground-cover-segmentation-challenge-by-duality-ai-lunate-ai/overview/evaluation)

## 在 Linux 服务器开始训练

准备 Python 3.10–3.12（推荐 3.11）、可创建虚拟环境的 Python 安装和 NVIDIA 驱动。数据卡标注压缩包合计约 15.8 GB，下载器会保留 ZIP 和解压后的 PNG。建议给数据、临时文件和几组检查点预留至少 45 GB。下面按单张 NVIDIA GPU 配置。[PyTorch 官方安装组合](https://pytorch.org/get-started/previous-versions/)

~~~bash
git clone https://github.com/Starry-Curry/CV_PJ.git
cd CV_PJ
bash scripts/setup.sh cu126
source .venv/bin/activate
python -m groundcover.prepare
python -m groundcover.train --experiment baseline --device cuda
~~~

安装脚本固定 PyTorch 2.7.1。可按服务器驱动把 `cu126` 换成 `cu118` 或 `cu128`。CPU 环境使用 `bash scripts/setup.sh cpu` 和 `--device cpu`。需要指定解释器可使用 `PYTHON=python3.11 bash scripts/setup.sh cu126`。已经有可用的 PyTorch 2.6+ 环境时，也可在该环境直接运行 `python -m pip install -r requirements.txt`。

下载器固定 Hugging Face 提交 `809a459b5cdff5b73586d15b93bd26682a7d71eb`，逐卷核对 SHA-256，依据 `pairs.csv` 提取配对样本。成功后生成 `data/syntheworld/dataset.json`。下载默认将每卷拆为 8 MiB 请求。连接中断后重跑同一命令即可复用已完成的分块。在适合 Hugging Face Hub 原生传输的服务器上也可用 `--transport hub`。数据盘可用 `--data-dir /path/to/syntheworld` 指定，训练和评估也传同一路径。[固定版本文件列表](https://huggingface.co/datasets/emiliiia/SyntheWorld-Ground-Cover-4Class/tree/809a459b5cdff5b73586d15b93bd26682a7d71eb)

### 先验证机器与数据管线

以下命令下载首个训练分卷和首个验证分卷，合计约 1.04 GB。训练命令从中固定抽取小样本。预览数据目录和运行目录与正式实验独立。

~~~bash
python -m groundcover.prepare --preview --transport range
python -m groundcover.train --experiment full --data-dir data/preview \
  --out runs/smoke --epochs 1 --limit-train 16 --limit-val 8 \
  --crop 128 --width 16 --batch-size 2 --workers 2 --device cuda
python -m unittest discover -s tests -v
~~~

## 训练、恢复与比较

| 实验 | 浅层 MixStyle | 边界辅助头 | 要检验的问题 |
| --- | --- | --- | --- |
| `baseline` | 关 | 关 | 随机初始化 U-Net 在源域上能达到什么水平 |
| `style` | 开 | 关 | 训练图之间混合特征统计量，能否减轻外观变化带来的退化 |
| `edge` | 关 | 开 | 从真值派生轮廓监督，能否改善建筑边缘和相邻地物分界 |
| `full` | 开 | 开 | 两个改动是否互补，额外收益来自哪一类 |

默认设置位于 [configs/train.json](configs/train.json)。四组使用相同的训练与验证划分、384 像素训练裁块、512 像素完整验证图、批量 4 和 40 个 epoch。命令行可覆盖设置，也可用 `--config my_config.json` 传入部分字段。显存紧张时可将所有对照组统一改为 `--batch-size 2 --crop 256`。MixStyle 需要同一训练批至少两张图。

~~~bash
# 全量数据审计，记录类别覆盖并按解码后的 RGB 检查跨划分重复图
python -m groundcover.audit --verify-rgb

# 顺序跑四组。已完成的 epoch 会被识别，运行结束后自动生成对比表
bash scripts/ablate.sh --device cuda

# 给四组增加两个随机种子，相同预算下估计结果的波动
SEEDS="42 43 44" bash scripts/ablate.sh --device cuda

# 首个训练分卷中，447/1003 张图含水体，水体仅占有效像素 1.59%。单独检验裁块策略
python -m groundcover.train --experiment full --water-crop-prob 0.5 --out runs/full-water-s42 --device cuda

# 单独恢复某次实验，读取该目录上次的配置和优化器状态
python -m groundcover.train --out runs/full-s42 --resume --device cuda

# 用同一个检查点评估干净验证图和两种固定外观扰动
python -m groundcover.evaluate --checkpoint runs/full-s42/best.pt --views clean haze blur
python -m groundcover.report runs/baseline-s42 runs/full-s42
~~~

`scripts/ablate.sh` 默认使用 `.venv/bin/python`。可用 `PYTHON`、`DATA_DIR`、`RUNS_DIR` 切换解释器、数据盘或运行目录。只有 `train` 的图像参与反向传播和 MixStyle 配对。验证固定使用 `val`，归一化采用固定的 RGB 线性缩放，训练程序没有 Kaggle 输入参数。

| 位置 | 内容 |
| --- | --- |
| `runs/<实验>-s<种子>/config.json` | 有效配置、样本数、清单哈希、类别、参数量、软件版本、GPU 和代码提交号 |
| `history.csv` | 每轮学习率、耗时、训练及验证损失、准确率、宏 Dice、mIoU、各类 Dice/IoU、验证边界区域 mIoU |
| `best.pt` / `last.pt` | 验证宏 Dice 最高的模型 / 最近完整 epoch 的模型、优化器、混合精度状态与日志 |
| `evaluation/<视图>/` | 指标 JSON、真值行 × 预测列的混淆矩阵、各源归档指标、原图/真值/预测/错误四联图 |
| `curves.png`、`comparison.csv`、`seeds.csv` | `report` 输出每个运行的曲线，以及各运行最佳轮和相同设置跨种子的汇总 |

推理与课程提交使用 `best.pt`。日志可随代码提交，较大的检查点可按课程要求提供单独下载链接。数据和运行产物由 Git 忽略。研究依据、指标定义、失败案例分析与展示安排见 [实验设计](docs/experiments.md)。

## 测试图推理与本地提交文件

先在官方验证集确定模型和推理设置。获取比赛测试包需具备对应 Kaggle 访问权限，训练阶段无需 Kaggle 账号。可从 Data 页下载，或在已配置 Kaggle CLI 的环境运行 `kaggle competitions download ground-cover-segmentation-challenge-by-duality-ai-lunate-ai -p data/kaggle --unzip`。将 `--images` 指向解压后实际的 `testing_images/Color_Images` 目录。[比赛数据](https://www.kaggle.com/competitions/ground-cover-segmentation-challenge-by-duality-ai-lunate-ai/data) · [Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/competitions.md)

~~~bash
python -m groundcover.predict --checkpoint runs/full-s42/best.pt \
  --images data/kaggle/testing_images/Color_Images --out outputs/full-masks --device cuda
python -m groundcover.submission --masks outputs/full-masks --out outputs/submission.csv
~~~

预测保留输入文件名和原始宽高，保存像素为 0–3 的单通道 PNG。大图默认以 512 像素窗口、96 像素重叠拼接 logits。中断后重跑相同推理命令可接续已完成的 PNG。如果课程包提供样例 CSV，可给导出命令追加 `--template path/to/sample_submission.csv` 核对全部 ID、类别和行序。

官方 CSV 的列为 `id,class,predicted`。每张图四行，例如 `0023_0` 到 `0023_3`。RLE 按**列优先**从上到下、从左到右展开，起始位置从 1 计数，空类写一个空格。测试包含非方形掩码与前导零 ID，可检出行列转置。命令的最终产物是本地 CSV。[官方 Evaluation](https://www.kaggle.com/competitions/ground-cover-segmentation-challenge-by-duality-ai-lunate-ai/overview/evaluation)
