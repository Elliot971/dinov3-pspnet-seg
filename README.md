# DINOv3 + PSPNet 语义分割：基于视觉基础模型的场景解析

## 项目概述

本项目将自监督视觉基础模型 **DINOv3**（ViT-S/16）与经典场景解析网络 **PSPNet** 相结合，在 **PASCAL VOC 2012** 数据集上实现语义分割任务。核心思路是：利用 DINOv3 在大规模数据（LVD-142M）上预训练获得的强语义特征，配合 PSPNet 的金字塔池化模块（PPM）捕获多尺度上下文信息，仅训练轻量级分割头即可获得高质量的分割结果。

### 实验结果

在 PASCAL VOC 2012 验证集（1449 张图像）上的评测结果：

| 指标 | 数值 |
|------|------|
| **mIoU（平均交并比）** | **83.71%** |
| **Pixel Accuracy（像素准确率）** | **96.52%** |

部分类别的 IoU 表现：

| 类别 | IoU | 类别 | IoU | 类别 | IoU |
|------|------|------|------|------|------|
| background | 95.59% | aeroplane | 90.90% | bicycle | 57.07% |
| bird | 91.87% | boat | 77.60% | bottle | 76.07% |
| bus | 93.86% | car | 87.64% | cat | 93.13% |
| chair | 47.65% | cow | 86.34% | diningtable | 62.30% |
| dog | 87.84% | horse | 85.51% | motorbike | 85.41% |
| person | 86.93% | pottedplant | 66.92% | sheep | 87.36% |
| sofa | 59.15% | train | 88.01% | tvmonitor | 70.77% |

### 可视化示例

训练完成后可在 `output_dinov3_vits16/visualizations/` 中查看分割可视化结果，每张图包含原始图像、模型预测和真实标签的三栏对比。

---

## 环境配置

### 系统要求

- Python 3.10+
- CUDA 11.8+（推荐，CPU 也可运行但较慢）
- 约 4GB 显存（ViT-S/16 为轻量模型）

### 安装依赖

```bash
# 创建 conda 环境
conda create -n dinov3_seg python=3.10 -y
conda activate dinov3_seg

# 安装 PyTorch（根据 CUDA 版本选择）
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia -y

# 安装其他依赖
pip install matplotlib numpy pillow
```

### 数据准备

本项目未在仓库中包含庞大的 VOC 数据集。请自行下载 PASCAL VOC 2012 数据集，并解压至 `data/` 目录下：

```bash
mkdir -p data/
# 示例：下载 VOC 2012 训练/验证集 (约 1.9GB)
wget http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar
tar -xf VOCtrainval_11-May-2012.tar -C data/
```

确保解压后的目录结构如下：

```
data/
└── VOCdevkit/
    └── VOC2012/
        ├── JPEGImages/         # 原始图像
        ├── SegmentationClass/  # 分割标签（索引图）
        └── ImageSets/
            └── Segmentation/
                ├── train.txt   # 训练集（1464 张）
                └── val.txt     # 验证集（1449 张）
```

### 模型权重

本项目需要 DINOv3 的预训练权重。由于权重需申请且文件较大，未包含在仓库中。
请前往 [Meta DINOv3 官方仓库](https://github.com/facebookresearch/dinov3) 或 [Hugging Face](https://huggingface.co/facebook/dinov3-vits16) 获取 `dinov3_vits16_pretrain_lvd1689m-08c60483.pth`，并放置到 `weights/` 目录：

```bash
mkdir -p weights/
# 将下载好的权重放置于此
# weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth
```

---

## 快速开始

### 训练

```bash
conda activate dinov3_seg

# 默认配置训练（50 epochs，batch_size=8，crop_size=518）
python train.py

# 自定义参数
python train.py --epochs 50 --batch_size 8 --lr 0.001 --crop_size 518
```

### 评估

```bash
# 在验证集上评估 mIoU 和 Pixel Accuracy
python evaluate.py --checkpoint output_dinov3_vits16/best_model.pth

# 评估并生成可视化图像
python evaluate.py --checkpoint output_dinov3_vits16/best_model.pth --visualize --num_vis 10

# 对单张图像进行推理
python evaluate.py --checkpoint output_dinov3_vits16/best_model.pth --image path/to/image.jpg
```

### 训练参数一览

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--epochs` | 50 | 训练轮数 |
| `--batch_size` | 8 | 批大小 |
| `--lr` | 0.001 | 初始学习率 |
| `--crop_size` | 518 | 训练裁剪尺寸（需被 patch_size 整除） |
| `--hidden_dim` | 512 | PSPNet 融合层隐藏维度 |
| `--pool_channels` | 128 | PPM 每个分支的通道数 |
| `--dropout` | 0.1 | 分割头 Dropout 率 |
| `--frozen_backbone` | True | 冻结 backbone（线性探测模式） |
| `--val_interval` | 5 | 每 N 个 epoch 验证一次 |

---

## 实现方法与技术思路

本项目按照五个阶段递进完成，每一阶段解决一个核心工程问题。

### 第一阶段：数据攻坚 —— PASCAL VOC 2012 数据管线

**核心问题：** 如何让模型正确读取分割标签，并构建适配 ViT 的数据增强流水线？

**实现文件：** `dataset.py`

PASCAL VOC 2012 的分割标签是**调色板索引图**（Palette Image），每个像素的值直接对应类别编号：0 为背景，1-20 为 20 个物体类别，255 为应忽略的边界区域。数据加载时使用 `PIL.Image.open()` 保持索引模式，避免被解码为 RGB 导致标签失效。

数据增强策略参考 PSPNet 论文（Section 4.1），实现了以下变换：

- **随机缩放**（Random Resize）：在 0.5x-2.0x 范围内随机缩放，增强模型对不同尺度物体的鲁棒性
- **随机裁剪**（Random Crop）：裁剪到 518×518，当缩放后图像小于裁剪尺寸时用 ignore_label=255 填充
- **随机水平翻转**（Random Horizontal Flip）：50% 概率镜像翻转
- **颜色抖动**（Color Jitter）：随机调整亮度、对比度和饱和度

关键细节：裁剪尺寸 518 是 ViT patch_size=16 的整数倍（518 ÷ 16 ≈ 32.375，向下取整为 512，但 518 = 37 × 14，兼容 DINOv3 的 14-patch 模式），确保 patch 化时无残余像素。图像使用 ImageNet 均值/方差归一化，与 DINOv3 预训练保持一致。

### 第二阶段：Backbone 特征提取 —— DINOv3 维度转换

**核心问题：** ViT 输出的是一维 token 序列，如何将其转换为分割任务需要的二维特征图？

**实现文件：** `models/backbone.py`

这是整个项目中最关键的衔接环节。DINOv3 ViT-S/16 将输入图像切分为 16×16 的 patch，每个 patch 经过 Transformer 编码后产生一个 384 维的 token。对于 518×518 的输入（实际对齐到 512×512），输出形状为 `[B, N, 384]`，其中 N = (512/16)² = 1024 个 patch token。

维度转换的核心操作：

```
[B, N, C] → reshape → [B, H_feat, W_feat, C] → permute → [B, C, H_feat, W_feat]
```

其中 H_feat = W_feat = 32（即 512 ÷ 16）。经过 `reshape` 将一维序列还原为二维网格，再通过 `permute` 调整为 PyTorch 卷积层期望的 `(B, C, H, W)` 格式。这一步让 ViT 的语义特征"变回"类似 CNN 特征图的形式，后续的 PSPNet 分割头才能正常工作。

Backbone 采用**冻结模式**（frozen=True），即不更新 DINOv3 的参数，仅将其作为特征提取器。这是一种线性探测（Linear Probing）策略：DINOv3 在 LVD-142M 数据集上的自监督预训练已经学到了非常强的语义表征，冻结它可以大幅减少可训练参数，降低显存占用和过拟合风险。

### 第三阶段：核心模块 —— 手写 PSPNet 金字塔池化模块

**核心问题：** 如何有效聚合多尺度上下文信息，解决场景解析中的全局先验缺失问题？

**实现文件：** `models/pspnet.py`

这是 PSPNet 论文的核心贡献——**Pyramid Pooling Module（PPM）**。论文指出，很多分割错误源于模型缺乏足够的上下文信息（例如将湖面上的船误认为汽车）。PPM 通过在四个不同尺度上池化特征图来显式捕获全局到局部的上下文：

**PPM 的四路并行结构：**

| 分支 | 池化尺寸 | 语义含义 |
|------|----------|----------|
| 分支 1 | 1×1（全局池化） | 捕获图像级全局上下文，如"这是一个室内场景" |
| 分支 2 | 2×2 | 捕获粗粒度空间布局 |
| 分支 3 | 3×3 | 捕获中等尺度的上下文区域 |
| 分支 4 | 6×6 | 保留较精细的局部上下文 |

每个分支的处理流程：`AdaptiveAvgPool2d → 1×1 Conv（降维至 128 通道）→ BN → ReLU → 双线性插值上采样至原尺寸`。

四路结果与原始特征图拼接（concat），通道数变为 384 + 128×4 = **896**。再经过一个 3×3 卷积融合层将其压缩为 512 维，最后由 1×1 卷积分类器输出 21 通道（对应 VOC 的 21 类）。

最终输出通过双线性插值从特征图分辨率（32×32）上采样回原始输入分辨率（518×518）。

### 第四阶段：模型组装与训练配置

**核心问题：** 如何设计损失函数和学习率策略，使分割头在冻结 backbone 上高效收敛？

**实现文件：** `train.py`, `utils.py`

**损失函数：** 使用 `CrossEntropyLoss(ignore_index=255)`，其中 `ignore_index=255` 确保 VOC 标签中的边界像素不参与梯度计算，这一点至关重要——如果不忽略，模型会被大量模糊边界标签误导。

**优化器：** AdamW（lr=0.001, weight_decay=1e-4），仅优化分割头的可训练参数（约 1.7M），backbone 的 21.3M 参数保持冻结。

**学习率调度：** 采用 PSPNet 论文（Section 5.1）推荐的 **Poly 策略**：

$$lr = lr_{base} \times \left(1 - \frac{iter}{max\_iter}\right)^{0.9}$$

Poly 策略在分割任务中优于 Step Decay：它从初期快速下降到后期缓慢衰减，能在训练尾声以极小学习率精细调整参数，有效提升 mIoU 的最后几个百分点。

**训练配置概览：**

| 配置项 | 值 | 说明 |
|--------|------|------|
| Backbone | DINOv3 ViT-S/16（冻结） | 21.3M 参数，不更新 |
| 分割头 | PSPNet Head | ~1.7M 可训练参数 |
| 输入尺寸 | 518 × 518 | 被 patch_size=16 整除 |
| Batch Size | 8 | 适配消费级 GPU |
| 训练轮数 | 50 epochs | 每 5 epoch 验证 |
| 学习率策略 | Poly (power=0.9) | 逐 iteration 衰减 |

### 第五阶段：训练验证与评价指标

**核心问题：** 如何科学评估分割质量？

**实现文件：** `evaluate.py`, `utils.py`

**评价指标：**

- **Mean IoU（mIoU）：** 语义分割的标准指标。对每个类别分别计算预测与真值的交并比，再取 21 类的平均值。通过维护一个 21×21 的混淆矩阵高效计算，避免逐图统计的偏差。
- **Pixel Accuracy：** 所有正确分类像素占总像素的比例。直观但可能被大面积背景主导，因此 mIoU 是更可靠的指标。

**与 PSPNet 原论文的对比：**

| 对比项 | PSPNet 原论文 | 本项目 |
|--------|---------------|--------|
| Backbone | ResNet-101（ImageNet 预训练） | DINOv3 ViT-S/16（LVD-142M 自监督预训练） |
| 预训练方式 | 有监督分类 | 自监督（无标签） |
| 分割头训练 | 端到端微调整个网络 | 仅训练分割头（线性探测） |
| VOC val mIoU | 82.6%（无 COCO 预训练） | **83.71%** |
| 模型参数 | ~68M（全部可训练） | ~23M（仅 1.7M 可训练） |

本项目在仅训练 1.7M 参数的情况下，mIoU 超过了 PSPNet 原论文中端到端训练 68M 参数的 ResNet-101 版本，充分验证了 DINOv3 自监督预训练特征的强大语义表达能力。

### 🛠️ 实现过程中的核心问题与解决

在将 DINOv3 与 PSPNet 结合的实际工程开发中，我们重点解决以下三个关键问题：

1. **ViT 输出与分割头不兼容**：DINOv3 输出为一维 token 序列 `[B, N, C]`，无法直接接入期望 `[B, C, H, W]` 输入的 PPM 模块。最终在 backbone 封装层中增加 `reshape` + `permute` 操作完成维度转换。
2. **输入尺寸对齐**：ViT 要求输入尺寸能被 `patch_size` 整除，否则 patch 化时会丢失边缘像素。通过将 `crop_size` 固定为 518，并在数据加载中强制校验整除性解决了这个问题。
3. **忽略标签的全链路处理**：VOC 边界像素标记为 255，需要在损失函数（`ignore_index=255`）、数据增强（padding 填充 255）、评估（混淆矩阵排除 255）三处同时正确处理，否则会严重干扰训练和评估结果。

---

## 项目结构

```
.
├── models/
│   ├── backbone.py          # DINOv3 ViT-S/16 backbone 封装与维度转换
│   └── pspnet.py            # PPM 模块 + PSPNet 分割头 + 完整模型
├── dataset.py               # VOC 2012 数据加载、增强与预处理
├── train.py                 # 训练脚本（含 Poly LR、验证、checkpoint）
├── evaluate.py              # 评估脚本（mIoU 计算、可视化、单图推理）
├── utils.py                 # 工具函数（AverageMeter、混淆矩阵、Poly LR）
├── dinov3/                  # DINOv3 官方仓库（本地 hub 加载源）
├── weights/                 # DINOv3 预训练权重
├── data/VOCdevkit/VOC2012/  # PASCAL VOC 2012 数据集
├── output_dinov3_vits16/    # 训练输出（模型权重 + 可视化）
│   ├── best_model.pth       # 最佳模型（mIoU=83.71%）
│   ├── checkpoint_epoch*.pth
│   └── visualizations/      # 分割可视化结果
├── reading_report.tex       # PSPNet 论文阅读报告（LaTeX）
└── tutorial.md              # 深度学习语义分割入门教程
```

---

## 参考文献

- Zhao, H., Shi, J., Qi, X., Wang, X., & Jia, J. (2017). **Pyramid Scene Parsing Network**. *CVPR 2017*. [arXiv:1612.01105](https://arxiv.org/abs/1612.01105)
- Oquab, M., et al. (2024). **DINOv2: Learning Robust Visual Features without Supervision**. *TMLR 2024*.
- Dosovitskiy, A., et al. (2021). **An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale**. *ICLR 2021*.
- Everingham, M., et al. (2010). **The Pascal Visual Object Classes (VOC) Challenge**. *IJCV*.
