# 四个本地数据集的训练规模与命令

## 结论

本地 4 个 `data.yaml` 不能合并成一个模型直接训练：合成集是 29 类实例分割，三个 Roboflow 数据集是 `monster/player` 二分类并混有框和多边形。因此采用两个模型：

1. 29 类具体怪物与通用角色分割模型：合成集最多训练 50 轮，提前停止耐心值 10；
2. 真实画面通用 `monster/player` 检测模型：使用 `keaizhou + maplestory_monster`，最多训练 30 轮，提前停止耐心值 8。

`kezhou` 不加入联合训练。它的 3915 个原始来源帧全部包含在 `keaizhou` 的 5697 个来源帧中；额外加入只会重复加权同一批视频内容，而 YOLO 已经会在线增强图像。

## 2026-08-10 实测数量

| 数据集 | 训练/验证/测试图片 | 实例与格式 | 跨集合近重复 | 用途 |
|---|---:|---:|---:|---|
| 合成 29 类分割集 | 2400 / 600 / 0 | 11877 个多边形 | 0 | 单独训练具体怪物类别分割模型 |
| `keaizhou` v2 | 8246 / 1031 / 578 | 115890 个实例；42199 框、73691 多边形 | 2544 对 | 真实二分类检测主数据集 |
| `kezhou` v14 | 5720 / 679 / 411 | 75665 个实例；2011 框、73654 多边形 | 1368 对 | 与 `keaizhou` 同源，当前不训练 |
| `maplestory_monster` v10 | 592 / 119 / 119 | 6306 个实例；31 框、6275 多边形 | 264 对 | 补充 809 个不同来源帧 |

四个数据集共有 20495 张图片。不能用这个总数计算单次训练轮数，因为模型任务不同，而且 `kezhou` 与 `keaizhou` 高度重复。

选定的真实检测联合集在转换前有：

- 训练 8838 张，验证 1150 张，测试 697 张；
- 训练集 93932 个 `monster` 和 7444 个 `player` 实例；
- 训练图片对应约 4688 个原始来源帧，其余主要是 Roboflow 增强版本；
- 批量大小 16 时，每轮约 553 个训练批次。

`keaizhou` 还有 67 个需要裁到图像边缘的框和 4 个完全不与图像相交、应删除的框。准备命令会在副本中修正并报告这些数量，不修改原始下载。

## epoch 推导

epoch 不能只由图片数量唯一决定，还取决于预训练权重、数据重复度、类别不平衡和验证曲线。这里使用“最大轮数 + 提前停止”：

| 模型 | 每轮训练批次 | 最大轮数 | 最大批次更新数 | 提前停止 |
|---|---:|---:|---:|---:|
| 29 类 YOLO26n-seg | 150 | 50 | 7500 | 10 轮无提升 |
| 二分类 YOLO26n detect | 553 | 30 | 16590 | 8 轮无提升 |

29 类分割模型此前训练 5 轮时指标仍逐轮上升，因此从 5 增加到 50，但由验证集控制提前停止。真实检测集虽然图片更多，但约一半训练图片是同源增强版本；30 轮已经提供约 1.66 万次批次更新，不建议一开始直接设为 100。若第 30 轮仍持续提升，再增加到 50 轮进行第二次实验。

按 RTX 5060 上此前 640 分辨率、批量大小 16 的实测吞吐粗略估算，分割训练约 1.3 至 1.7 小时，真实检测训练约 2.4 至 3.0 小时。检测集每张图的实例更密集，实际时间应以第 1 轮为准。

## Windows 训练命令

更新可编辑安装，使新增命令进入虚拟环境：

```powershell
D:\maple_auto\.venv\Scripts\python.exe -m pip install --no-cache-dir --no-deps --no-build-isolation -e D:\maple_auto
```

这里关闭隔离构建，直接复用虚拟环境中已经安装的 `setuptools`，避免只为刷新本地命令入口再次联网下载构建依赖。

### 1. 直接生成联合训练清单

本机的 `data/prepared/maplestory_real_detect_combined.yaml` 直接引用两个下载数据集，不复制图片。内容如下：

```yaml
train:
  - D:/maple_auto/data/keaizhou/keaizhou.v2-----ai_1.96_f6---.yolo26/train/images
  - D:/maple_auto/data/maplestory_monster/maplestory_monster.v10i.yolo26/train/images
val:
  - D:/maple_auto/data/keaizhou/keaizhou.v2-----ai_1.96_f6---.yolo26/valid/images
  - D:/maple_auto/data/maplestory_monster/maplestory_monster.v10i.yolo26/valid/images
test:
  - D:/maple_auto/data/keaizhou/keaizhou.v2-----ai_1.96_f6---.yolo26/test/images
  - D:/maple_auto/data/maplestory_monster/maplestory_monster.v10i.yolo26/test/images

nc: 2
names:
  0: monster
  1: player
```

Ultralytics 的检测数据加载器会把多边形外接为检测框；若同一数据源混有原生检测框和多边形，它会保留转换后的框并丢弃分割轮廓。本机完整扫描结果为训练集 8838 张、101356 个去重后实例，验证集 1150 张、13110 个去重后实例，均为 `0 corrupt`。

如需先物理复制并清洗全部标签，可继续使用 `maple-prepare-detection-dataset` 和 `maple-combine-detection-datasets`；它们属于更严格但占用额外磁盘的可选路径，不是本次训练的前置条件。

### 2. 训练真实画面二分类检测模型

```powershell
D:\maple_auto\.venv\Scripts\maple-train.exe `
  --data data\prepared\maplestory_real_detect_combined.yaml `
  --task detect `
  --model yolo26n.pt `
  --epochs 30 `
  --patience 8 `
  --image-size 640 `
  --batch 16 `
  --workers 0 `
  --device 0 `
  --project runs\entities `
  --name yolo26n_detect_real_combined_30epochs
```

若 RTX 5060 报显存不足，只把 `--batch 16` 改为 `--batch 8`，不要降低输入分辨率后与 640 实验直接比较。

### 3. 训练 29 类合成分割模型

```powershell
D:\maple_auto\.venv\Scripts\maple-train.exe `
  --data data\generated\entities_segment\data.yaml `
  --task segment `
  --model yolo26n-seg.pt `
  --epochs 50 `
  --patience 10 `
  --image-size 640 `
  --batch 16 `
  --workers 0 `
  --device 0 `
  --project runs\entities `
  --name yolo26n_segment_synthetic_50epochs
```

## 验收方式

训练结束后不要只比较训练损失。检测模型重点查看验证和测试的 `mAP50-95(B)`、`player` 召回率以及独立游戏截图；分割模型查看 `mAP50-95(M)` 和具体怪物类别的漏检。三个真实数据集都包含连续视频帧，内部验证结果可能偏乐观，最终判断必须保留一组没有进入这四个数据集的真实截图。
