# 实验设计与分析

## 任务与可检验的结论

课程版把 SyntheWorld 的八类地表标注合并为四类，类别编号依次为其他 0、建筑 1、水体 2、树木 3。道路、农业用地等合并到“其他”。255 表示未定义或非完全不透明的像素，损失、重叠指标和边界监督均排除相应位置。每个样本 ID 保留源归档前缀。官方按解码后图像的 RGB 哈希划分，训练与验证之间无完全相同的 RGB 图。[课程数据卡和许可](https://huggingface.co/datasets/emiliiia/SyntheWorld-Ground-Cover-4Class)

验证图也来自 SyntheWorld。原始论文的跨数据集实验显示，合成数据带来的收益随目标数据分布而变。本项目分别测量模型对地物分界的识别能力，以及光照、色彩或清晰度变化后的分数变化。干净验证图可以测量源域分割精度。预先固定的外观扰动只能测量特定敏感性。真实域的泛化结论需要另有符合课程与原赛规则的独立评测证据。[Song 等，WACV 2024](https://arxiv.org/abs/2309.01907) · [原赛任务说明](https://www.kaggle.com/competitions/ground-cover-segmentation-challenge-by-duality-ai-lunate-ai/overview)

## 两个首分卷的实测分布

用 `prepare --preview` 分别下载训练与验证首卷，再运行 `python -m groundcover.audit --data-dir data/preview --verify-rgb --out outputs/preview-audit.json`。下表为各类在有效像素中的占比，分母排除 255。两个分卷之间逐图解码 RGB 并计算 SHA-256，匹配数为 0。这里的比例只描述首卷，全量实验用全部 30 卷重算。

| 分卷 | 图数 | 其他 | 建筑 | 水体 | 树木 | 含水体的图 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train / part-000 | 1,003 | 42.01% | 27.60% | 1.59% | 28.80% | 447 |
| val / part-000 | 1,003 | 41.77% | 26.93% | 1.70% | 29.60% | 472 |

水体出现在接近一半的图中，但覆盖面积很小，四类宏 Dice 却给水体同等权重。因此另设一个针对裁块的对照。设 `--water-crop-prob 0.5` 时，训练阶段为每张图以 0.5 概率尝试保留水体。若图中有水，先均匀选取一个水像素，再在所有能覆盖该像素的裁块位置中均匀采样。无水图照常随机裁剪，训练图数量和每轮步数相同。在相同种子下与 `full` 比较水体 Dice、漏检率和水体误报，后两项可从验证混淆矩阵计算。标准四组对照均使用 `--water-crop-prob 0`。

## 方法与假设

| 设计 | 实现 | 如果假设成立，应看到什么 |
| --- | --- | --- |
| 监督基线 | 五级 U-Net 编码器，以跳连恢复局部细节。默认通道为 32、64、128、256、512，使用 GroupNorm 和双线性上采样。所有权重随机初始化。 | 从学习曲线和混淆矩阵判断哪些类别学得慢，哪些错误集中在分界处 |
| 外观泛化 | 第一级编码特征上以 0.5 概率做 MixStyle。同一训练批内选不同图像作配对，按 Beta(0.3, 0.3) 权重插值逐通道均值与标准差，保留空间坐标和标签。推理时关闭。 | `style` 相对 `baseline` 在固定薄雾和模糊下的 Dice 降幅较小。若颜色是水体的重要线索，水体 Dice 也可能下降 |
| 边界监督 | 用四邻域有效标签变化产生两侧边界，在最高分辨率的解码特征加 1 × 1 卷积。辅助 BCE 正类权重按当前批量计算，上限 15。忽略像素周围一圈不作边界监督。 | `edge` 提高边界带 mIoU，特别是建筑物与其他的交界。轮廓细碎的树冠可能出现相反结果 |

U-Net 的跳连为基线提供结构先验。MixStyle 来自源域特征统计混合研究。本项目的轻量边界辅助头借鉴显式形状监督思路，参数仅随最终解码层通道数线性增加。课程贡献应写成“在合成航拍四类任务中验证哪些设计有效、何处失效”，并基于实验说明交互作用。[U-Net](https://arxiv.org/abs/1505.04597) · [MixStyle](https://arxiv.org/abs/2104.02008) · [Gated-SCNN](https://openaccess.thecvf.com/content_ICCV_2019/papers/Takikawa_Gated-SCNN_Gated_Shape_CNNs_for_Semantic_Segmentation_ICCV_2019_paper.pdf)

四组共享交叉熵加 0.5 倍多类 soft Dice 的分割目标。soft Dice 按当前批中有真值的类别平均，其他类的误报仍由交叉熵约束。`edge/full` 另加 0.2 倍辅助 BCE。优化器用 AdamW，基础学习率 0.0005、权重衰减 0.0001，40 轮默认含 3 轮线性预热，之后余弦降至基础学习率的 2%。几何增强为配对裁剪、90° 旋转和镜像，同批策略在四组间一致。训练图额外施加 0.9–1.1 的亮度系数。

## 实验顺序

1. **先测数据。** 完整执行 `groundcover.audit --verify-rgb`，列出每类的像素占比和含该类的图像数量。两者分别回答“这一类占多少面积”和“模型有多少次机会看到它”。数据卡报告精确重复为零，哈希核验无法排除视觉相近的场景。
2. **完成 2 × 2 消融。** 同一随机种子跑 `baseline/style/edge/full`。同一数据清单、训练预算、预处理和检查点规则下比较。计算预算紧时优先保证这四组可比，再补共同的种子。每组均有最佳验证轮、参数量和逐轮耗时。
3. **检验稳健性。** 四组的 `best.pt` 均执行 `evaluate --views clean haze blur`。薄雾将 RGB 与灰度 220 按 0.75/0.25 混合，模糊用半径 1.5 像素的高斯滤波。扰动只作用于验证 RGB，真值与相同图像的配对关系保留。逐个模型计算干净分数减扰动分数。
4. **解释失败。** 比较水体被分到其他或树木的比例、建筑边缘错分以及不同源归档的分数。四联图依次为 RGB、真值、预测、错误位置，黄色表示错误，紫色表示忽略。用相同 ID 并排展示两个模型，记录共同失败和改进后退化的例子。
5. **估计波动和交互。** 保持同一批种子，报告每组最佳验证宏 Dice 的均值与样本标准差。按种子计算 `(full − edge) − (style − baseline)`，观察边界监督是否改变风格混合的收益。三次运行主要用于展示方向和波动范围。

## 分数的定义

原赛说明以四类 Dice 的平均值评分。仓库在整个选定验证集上累积一张 4 × 4 混淆矩阵。对每类取 `2TP / (2TP + FP + FN)` 与 `TP / (TP + FP + FN)`，分别得到 Dice 和 IoU，再算宏平均。预测和真值都缺席的类在本地记为空值，单侧缺席的得 0。正式比较应检查全部四类在完整验证集的支持数，尤其留意快速验证中的缺类情况。[原赛评分说明](https://www.kaggle.com/competitions/ground-cover-segmentation-challenge-by-duality-ai-lunate-ai/overview/evaluation)

`val_boundary_miou` 仅在**真值边界带**内累积语义混淆矩阵。边界带包含相邻异类像素两侧及其一像素扩张，排除忽略区邻域。它用于区分“轮廓更准”和“地物内部更准”两种收益。论文结果表可用干净宏 Dice、mIoU、建筑/水体/树木 Dice、边界带 mIoU、薄雾与模糊下的宏 Dice 下降量。附表保留包含其他类在内的四类明细。

## 模糊条件下的监督与上下文对照

原宽度的 `full` 在完整验证集的高斯模糊视图上得分最高，宽度 48 的 `edge` 在干净边界带上得分最高。为检验图像与监督是否应该一起考虑，我们设计**同核软标签**。训练时为 RGB 采样离散高斯或线性运动核。在有标注的像素上，用同一个核卷积四类 one-hot 掩码，按核覆盖到的有效像素权重归一化，再与原硬标签插值。只有交叉熵读取该软分布，Dice、掩码和验证指标仍按原类别。清晰图用单位核，图像边缘保持硬标签，填充值 255 无损失权重。推理网络和参数量保持一致。

模糊增强已有先例，CCMBA 按语义区域合成空间变化的运动模糊。标签放松也已有先例，Zhu 等最大化边缘邻域类别的概率和。同核软标签在此项目中的假设是，给定模糊方向和强度时，核加权的局部类别比例能提供更合适的监督。`rgb-blur` 保留硬标签，`uniform-soft-targets` 对相同的模糊样本使用固定 5×5 均匀混合，`matched-soft-targets` 使用该图确切的核权重。三组共享输入增强和插值权重。与两个对照都比较，才能分辨收益来自增强、通用软化还是核匹配。 [CCMBA，CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Aakanksha_Improving_Robustness_of_Semantic_Segmentation_to_Motion-Blur_Using_Class-Centric_Augmentation_CVPR_2023_paper.pdf#page=1) · [边界标签放松，CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/Zhu_Improving_Semantic_Segmentation_via_Video_Propagation_and_Label_Relaxation_CVPR_2019_paper.pdf#page=4)

`semantic-boundary` 在最终语义 logits 上对四邻域的有效异类像素施加双向类别排序损失。每一侧的真值类别都应超过另一侧的类别。同一组其余设置沿用 `edge`，所以可以测出这项监督相对于辅助二分类边界头的增益。已有 Active Boundary Loss 优化边界的方向对齐，BASeg 结合空间和结构惩罚。这里使用相邻标签对和两边 logits，省去边界匹配网络，也保留与其他增强的独立对照。 [Active Boundary Loss，AAAI 2022](https://arxiv.org/abs/2102.02696) · [BASeg，2026 预印本](https://arxiv.org/abs/2608.15683)

`full-image` 将训练裁块从 384×384 改为 512×512，模型宽度和优化步数保持一致，并应同时报告用时。完整上下文有效时，可再测轻量多尺度解码。现有 CCASeg 在 iSAID 上检验过多尺度卷积交叉注意力。 [CCASeg，WACV 2025](https://openaccess.thecvf.com/content/WACV2025/papers/Yoo_CCASeg_Decoding_Multi-Scale_Context_with_Convolutional_Cross-Attention_for_Semantic_Segmentation_WACV_2025_paper.pdf#page=1)

[筛选配置](../configs/augmentation-pilots.json)用固定的 4,096 对训练样本、1,024 对验证样本、种子 42 和 6 轮训练比较这六个方案。`clean` 为干净图，`blur` 为半径 1.5 的高斯模糊，`motion` 为未用于训练增强的较长斜向运动模糊。对照最终汇报同时看干净宏 Dice、两种模糊下的宏 Dice 和边界带 mIoU。筛选结果用于确定值得用全量训练复核的方案。

## 课程提交与 10 分钟展示

按课程安排，第 15–16 周小组展示，第 18 周 1 月 5 日向 eLearning 提交。最终提交保留代码提交号、所用 `config.json`、`best.pt` 或可访问的外链、逐轮 `history.csv`。用 `groundcover.report` 从同一份日志出曲线和消融表。论文采用 CVPR 2027 双栏模板，按课程要求控制正文在 8 页以内，参考文献另计。可用约 1 页介绍任务与域差异，2 页说明方法，1 页说明设置，3 页呈现消融/扰动/失败案例，1 页讨论局限与结论。[CVPR 2027 官方模板](https://github.com/cvpr-org/author-kit)

展示可分配 1 分钟介绍任务与划分，2 分钟解释两项改动，3 分钟展示消融和各类得失，3 分钟分析扰动和图像案例，最后 1 分钟给出结论。图表标明数据范围和运行种子，若有经确认可用的外部评测分数，单列展示。
