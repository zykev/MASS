# 口内图像的二维 MASS 预训练与评测

这是 [Stanford-AIMI/MASS](https://github.com/Stanford-AIMI/MASS)（CVPR 2026）在 2D RGB 口内照上的二维适配，用于与 MAE / Swin-MAE / DINOv2 / SimCLR / VoCo 及本仓库方法做横向对比。原仓库为 3D 单通道医学体数据实现，其官方 3D 权重（`mass_base.pth`）与二维 RGB 模型不兼容，因此按相同病例级 split 从头预训练。

## 设计与配置口径

- **运行环境**：直接使用 `intraoral` conda 环境（`/home/zychen/miniconda3/envs/intraoral`，已含 `torch 2.7`、`segment_anything_hq 0.3`、`cv2`、`einops`、`PIL`），**不依赖 `h5py` 或额外 SAM2 环境**。
- **架构（原版通道）**：`baselines/MASS/models_2d/iris_2d.py`（`Iris2D`），严格保留原版 5 级通道 `[32, 64, 128, 256, 512]`、`BasicBlock2D`（pre-act 残差）、`InstanceNorm2d`、4 次 2× 下采样（strides `1/2/4/8/16`）、3 级深层先验融合（`x5, x4, x3`）、`TaskEncodingLayer_SubPixel2D`（2D `PixelShuffle`/`PixelUnshuffle` + 可插值 `LearnablePositionalEncoding2D`）与 `HierarchyPriorClassifier2D`。
  - 参数量：Encoder `12.55M` / Decoder `31.90M` / Task Embedding `28.36M` / Classifier `0.84M` / Total `73.65M`。
- **数据粒度**：仅使用共享病例级 split 的 `train` 分区 `full` 全口图像（默认 `train_test_seed0_test0p2_own_aidc_metadent.json`，可通过 `SPLIT_JSON` 切换为 `train_test_seed0_test0p2_no_odontify.json`）。
- **离线类无关掩码（SAM-HQ）**：使用 `segment_anything_hq.SamAutomaticMaskGenerator` 对 `train` 全口图生成类无关二值掩码栈，经面积比过滤（`0.002–0.85`）+ IoU NMS 去重（`0.80`，单图最多保留 `48` 个），按 bit-pack 压缩存储为 `.npz`（无 HDF5 多进程锁隐患，支持断点续跑与可视化质检）。
  - 官方零样本权重已下载至 `.checkpoints/intraoral/sam_hq_vit_b.pth`（严格无牙科标注先验；注意不要使用 `segmentanytooth_vit_tiny.pt`，因其点提示 IoU 头未训练，不适用于 `SamAutomaticMaskGenerator`）。可通过 `SAM_MODEL_TYPE` / `SAM_CHECKPOINT` 切换 `vit_b` / `vit_l` / `vit_h` / `vit_tiny`。
- **训练配方（统一 `448×448`）**：
  - 双视角重叠裁剪（`overlap_ratio=0.67`），70% letterbox + 30% shortest-side 视角，弱增强 reference + 强增强 target（**关闭水平翻转**，避免破坏左右象限 FDI 方位先验），ImageNet 归一化。
  - 每张图采样最多 `K=13` 个掩码槽位（其中 1 个替换为全内容前景掩码，对齐原版 `ones_mask_prob=1.0`）；仅对 reference 非空的有效槽位计算原版自适应 `BinaryDiceLoss + BinaryCrossEntropyLoss`。
  - 原版 `Lamb(lr=2e-3, wd=1e-5)` + `OneCycleLR` + `bf16` AMP + EMA（decay `0.99`）。
- **实测显存（RTX 3090 24GB，`448×448`, `K=13`, `bf16`）**：
  - `batch_size=4`（无 checkpointing）：~`9.5 GB`/卡
  - `batch_size=4` + `--use_checkpoint`：~`4.9 GB`/卡
  - `batch_size=8` + `--use_checkpoint`：~`9.3 GB`/卡

## 运行步骤

### 1. 生成训练集 SAM-HQ 类无关自动掩码

```bash
# 建议先抽 20 张图做质检，查看 vis/ 下的叠加图
CUDA_VISIBLE_DEVICES=0 ./baselines/MASS/scripts/gen_samhq_masks.sh --max_images 20

# 全量多卡生成（自动跳过已完成的 .npz，支持断点续跑）
CUDA_VISIBLE_DEVICES=0,1,2,3 ./baselines/MASS/scripts/gen_samhq_masks.sh

# 如需指定官方通用 SAM-HQ 权重或切换 split：
# SAM_MODEL_TYPE=vit_b SAM_CHECKPOINT=.checkpoints/intraoral/sam_hq_vit_b.pth \
# SPLIT_JSON=.datasets/intraoral/train_test_seed0_test0p2_no_odontify.json \
# OUTPUT_DIR=baselines/MASS/data_cache/samhq_masks_no_odontify \
# CUDA_VISIBLE_DEVICES=0,1,2,3 ./baselines/MASS/scripts/gen_samhq_masks.sh
```

### 2. 2D MASS 分布式预训练

```bash
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 ./baselines/MASS/scripts/train_dental.sh

# 显存更紧或想开大 batch 时可加 --use_checkpoint：
CUDA_VISIBLE_DEVICES=0,1,2,3 BATCH_SIZE=8 ./baselines/MASS/scripts/train_dental.sh --use_checkpoint

# 断点续训（校验 split SHA-256 与通道配置）：
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 ./baselines/MASS/scripts/train_dental.sh \
  --resume exp/mass_dental_448_own_aidc_metadent/checkpoint-latest.pth
```

Checkpoint 命名与 MAE / Swin-MAE / VoCo 对齐：每 `SAVE_EPOCHS`（默认 20）个 epoch 存 `checkpoint-<epoch>.pth`，同时更新 `checkpoint-latest.pth`；内含 `ema_model` 与 `model`。

### 3. 接入 `compare/` 与 `application/` Phase 1 评测

- **表征对比（`compare/`）**：已注册模型名 `mass_adapted`（[compare/adapters/mass.py](../../compare/adapters/mass.py)、[compare/configs/models.yaml](../../compare/configs/models.yaml)）。默认读取 `ema_model` 的 `UNet_Encoder2D` 最深层 `x5`（`448×448` letterbox 输入 → `28×28×512`，stride 16；global 特征为 valid-patch mean）。
  ```bash
  python -m compare.cli extract --model mass_adapted --run <run_name>
  # 或显式覆盖 checkpoint：
  python -m compare.cli extract --model mass_adapted=baselines/MASS/exp/<run>/checkpoint-100.pth --run <run_name>
  ```
- **下游牙齿分割（`application/` Phase 1）**：已注册 encoder 方法 `mass`（[application/models/backbones.py](../../application/models/backbones.py) 中 `MASSWrapper` 与 [application/configs/phase1_experiments.yaml](../../application/configs/phase1_experiments.yaml)）。导出 `[x3, x4, x5]`（fine → coarse，通道 `(128, 256, 512)`，strides `(4, 8, 16)`），兼容 `DenseLinearSegHead`（读 `x5`）与共享 `UnifiedSegDecoder`（`1/4, 1/8, 1/16, 1/32` 规范金字塔）：
  ```bash
  python application/phase1/train_phase1.py --experiment phase1_mass_linear_5shot_seed0_aug
  python application/phase1/train_phase1.py --experiment phase1_mass_decoder_full_aug
  ```
