# 航拍地表覆盖分割项目交接

**八组全量主实验、六组增强预实验和 RGB 模糊全量对照均已完成。** 宽度 48 的 `edge` 在已完成模型中仍是干净验证集首选，RGB 模糊训练是两种模糊评估的首选。512 整图训练进行中。状态更新至 2026 年 12 月 5 日。

## 任务与实验口径

输入 512×512 的航拍 RGB 图，每个像素预测其他、建筑、水体、树木之一。课程版 SyntheWorld 的 30 个分卷均已下载和校验。完整划分包含 24,080 对训练样本和 6,020 对验证样本，跨划分的完全相同 RGB 图为 0。水体占训练集有效像素的 1.51%，忽略像素编码为 255。 [课程数据卡](https://huggingface.co/datasets/emiliiia/SyntheWorld-Ground-Cover-4Class)

所有模型从随机权重初始化。`baseline` 是五级 U-Net，`style` 增加浅层 MixStyle，`edge` 增加边界辅助头，`full` 同时启用两项。主实验在宽度 32 和 48 下各跑这四组，使用相同的完整划分、种子 42、384 像素训练裁块、批量 4 和 40 轮训练。每组用干净验证集的最高宏 Dice 选择检查点，再用同一批 6,020 张验证图分别测干净、固定薄雾和高斯模糊。边界带 mIoU 只统计真值边界附近的像素。 [方法与实验设计](experiments.md)

## 全量主实验

| 宽度 | 实验 | 最佳轮 | 干净宏 Dice | 干净 mIoU | 干净边界带 mIoU | 薄雾宏 Dice | 模糊宏 Dice |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | baseline | 40 | 0.97050 | 0.94317 | 0.81546 | 0.96900 | 0.87892 |
| 32 | style | 39 | 0.97022 | 0.94263 | 0.81381 | 0.96899 | 0.89192 |
| 32 | edge | 40 | 0.97099 | 0.94408 | 0.81804 | 0.96969 | 0.90546 |
| 32 | full | 39 | 0.97057 | 0.94327 | 0.81553 | 0.96913 | **0.91751** |
| 48 | baseline | 40 | 0.97293 | 0.94772 | 0.83024 | 0.97148 | 0.91322 |
| 48 | style | 40 | 0.97273 | 0.94733 | 0.82902 | 0.97127 | 0.90332 |
| 48 | edge | 39 | **0.97356** | **0.94890** | **0.83379** | **0.97215** | 0.90767 |
| 48 | full | 40 | 0.97348 | 0.94874 | 0.83300 | 0.97203 | 0.87286 |

- `edge` 从宽度 32 加到 48，干净宏 Dice 提高 0.26 个百分点，边界带 mIoU 提高 1.58 个百分点。参数由约 724 万增至 1,629 万，单卡训练由约 2.85 小时增至 4.49 小时。
- 同样固定在宽度 48 时，`edge` 相比 `baseline` 的边界带 mIoU 提高 0.36 个百分点，干净宏 Dice 提高 0.06 个百分点。
- MixStyle 对高斯模糊的效果随宽度变化。加入边界监督的配对中，`full` 相比 `edge` 在宽度 32 提升 1.20 个百分点，在宽度 48 下降 3.48 个百分点。无边界监督的配对也出现同方向的反转。这是种子 42 在 SyntheWorld 验证集上的观察结果。

[主实验原始精度 CSV](results/main-results.csv) · [结果对比图](results/results-overview.png) · [八组逐轮验证曲线](results/learning-curves.png)

可视化包汇集五页 PDF、五张 PNG 和原始 CSV，包括两组补做目前可用的结果和同图预测对照。黄色标出错误像素。 [下载组内可视化 ZIP](https://github.com/Starry-Curry/CV_PJ/releases/download/course-review-2026-12-05/CV_PJ_results_visuals_2026-12-05_followups.zip)

## 增强预实验

六组均以宽度 48 的 `edge` 为起点，从随机权重训练 6 轮，使用固定的 4,096 对训练样本和 1,024 对验证样本。表中变化相对于同预算参照组，单位为百分点。运动模糊评估用的是训练增强中未使用的较长斜向核。

| 方案 | 干净宏 Dice 变化 | 高斯模糊宏 Dice 变化 | 运动模糊宏 Dice 变化 | 干净边界带 mIoU 变化 |
| --- | ---: | ---: | ---: | ---: |
| 只模糊训练 RGB | −0.13 | **+5.23** | +3.20 | −0.86 |
| 均匀软标签 | −0.48 | +5.15 | **+3.21** | −1.39 |
| 同核软标签 | −0.82 | +4.85 | +2.67 | −2.23 |
| 最终语义边界监督 | +0.03 | −1.40 | −0.36 | +0.07 |
| 512 整图训练 | **+1.13** | +0.29 | +1.37 | **+2.98** |

同核软标签是项目自己的方法假设。用施加给 RGB 的同一个模糊核，对边界附近的 one-hot 类别分布加权，再与硬标签混合。只模糊 RGB 和固定均匀软标签是两个独立对照。当前同核方案在干净、两种模糊和干净边界指标上均低于只模糊 RGB，应作为有对照的负结果纳入报告。

[增强筛选配置](../configs/augmentation-pilots.json) · [预实验原始精度 CSV](results/augmentation-pilots.csv)

## 全量补做

两组均从随机权重开始，沿用宽度 48 的 `edge`、种子 42、批量 4 和官方完整划分。RGB 组以 0.35 概率对训练 RGB 加模糊，标签保持硬标签。512 组使用完整图像训练。评估使用同一批 6,020 张图，检查点按干净验证宏 Dice 选择。

| 完成的配置 | 最佳轮 | 干净宏 Dice | 薄雾宏 Dice | 高斯模糊宏 Dice | 运动模糊宏 Dice | 干净边界带 mIoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 宽度 48 edge 对照 | 39 | 97.3562% | 97.2149% | 90.7673% | 85.0940% | 83.3790% |
| 只模糊训练 RGB | 40 | 97.2822% | 97.1646% | 95.8967% | 90.7209% | 82.8916% |

只模糊训练 RGB 在高斯模糊和运动模糊分别提升 5.13 和 5.63 个百分点，干净宏 Dice 下降 0.07 个百分点。干净边界带 mIoU 下降 0.49 个百分点。两组训练用时均约 4.49 小时。运动模糊采用与训练不同的较长斜向核。

512 整图组在本快照已完成第 24/40 轮。截至该轮，最高干净宏 Dice 为 97.3593%（第 24 轮），同轮干净 mIoU 为 94.8957%，边界带 mIoU 为 83.3737%。最后五轮平均 10.8 分钟。整图组的四种完整评估将在 40 轮结束后生成。

[补做对比图](results/full-followups.png) · [已完成补做原始精度 CSV](results/full-followup-results.csv) · [快照进度](results/followup-status.json)

## 源码与可恢复产物

| 产物 | 版本或服务器路径 |
| --- | --- |
| 八组全量实验源码 | `86fa9653004268394e69c0cfaaf88541f78a3dbd` |
| 六组预实验与两组全量补做源码 | `7754b1ce1f7f8998713225900bcde0483a31effe` |
| 完整数据 ZIP、源清单和审计 | `/mnt/data/CV_PJ/syntheworld-809a459/` |
| 干净验证首选模型 | `/mnt/data/CV_PJ/formal-s42-86fa965/edge-w48-s42/epoch-40/best.pt` |
| 模糊验证首选模型 | `/mnt/data/CV_PJ/formal-s42-86fa965/followup-rgb-blur-w48-s42/epoch-40/best.pt` |
| 训练配置、逐轮日志和续训状态 | `/mnt/data/CV_PJ/formal-s42-86fa965/<运行名>/epoch-*/` |
| 三种扰动的原始评分、混淆矩阵和同图示例 | `/mnt/data/CV_PJ/formal-s42-86fa965/overnight/evaluations/` |
| 预实验分组评估与可恢复代码 | `/mnt/data/CV_PJ/formal-s42-86fa965/augmentation-pilots/` |

归档目录名表示保存时已完成的训练轮数。`best.pt` 记录所选最佳轮，`last.pt` 保存最新模型和优化器状态。比如加宽 `edge` 的第 40 轮归档中，`best.pt` 对应第 39 轮。归档目录内可运行 `sha256sum -c SHA256SUMS` 校验文件。完整数据、全部检查点与续训文件存放于 OSS。组员可下载两份约 62 MiB 的推理权重。 [干净验证首选模型](https://github.com/Starry-Curry/CV_PJ/releases/download/course-review-2026-12-05/edge-w48-s42-best.pt) · [模糊验证首选模型](https://github.com/Starry-Curry/CV_PJ/releases/download/course-review-2026-12-05/followup-rgb-blur-w48-s42-best.pt) · [Release 与 SHA-256 校验](https://github.com/Starry-Curry/CV_PJ/releases/tag/course-review-2026-12-05)

## 在 DSW 复跑

本机实测为 ZW810E、Python 3.12.3、PPU 环境 PyTorch 2.7.0。先进入能访问 PPU 的 DSW 执行环境，`PPU_PYTHON` 指向该环境的 Python。数据解压和训练写入用有足够空间的本地盘，持久备份用 OSS。

```bash
PPU_PYTHON="$(command -v python3)"
"$PPU_PYTHON" -c 'import torch; print(torch.cuda.get_device_name(0)); print(torch.ones(2, device="cuda").sum().item())'

STAGING=/tmp/cvpj-reproduce
DATA_DIR="$STAGING/syntheworld"
mkdir -p "$DATA_DIR/.download"

# 可读 OSS 挂载时复用已校验的 ZIP，元数据由 prepare 从固定数据版本读取
cp -a /mnt/data/CV_PJ/syntheworld-809a459/data "$DATA_DIR/.download/"
"$PPU_PYTHON" -m groundcover.prepare --data-dir "$DATA_DIR" --transport range

# 用原实验源代码复现宽度 48 的四组消融
git worktree add --detach "$STAGING/source-86fa965" 86fa965
(
  cd "$STAGING/source-86fa965"
  PYTHON="$PPU_PYTHON" DATA_DIR="$DATA_DIR" RUNS_DIR="$STAGING/runs-width48" \
    bash scripts/ablate.sh --device cuda --width 48
)
```

无 OSS 挂载时可以直接运行 `groundcover.prepare` 下载该固定版本。复现宽度 32 时使用独立的 `RUNS_DIR` 和 `--width 32`。NVIDIA 环境的安装与推理步骤见 [仓库 README](../README.md)。

## 组内审阅与剩余任务

- **目前可以先审阅。** 已归档的八组主实验和六组预实验足以开始写课程论文与制作展示。
- 等 512 整图组完成，再汇总四种评估、边界指标和实际训练用时。全量补做的配置、状态和对比结果归档到 `/mnt/data/CV_PJ/formal-s42-86fa965/full-followups/`，检查点在第 1 轮、每 5 轮和最终轮备份。
- 课程论文主结果表使用全量验证成绩，预实验单列。正文用 CVPR 2027 双栏模板，按课程要求控制在 8 页以内。正式提交包还需整合 PDF、代码、最佳检查点链接和逐轮日志。
- Kaggle 测试推理是独立环节。公开榜提交前，由组内向助教确认课程数据与原赛的适用规则。 [推理与提交说明](../README.md#测试图推理与本地提交文件)
