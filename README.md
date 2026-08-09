# 冒险岛怪物与角色视觉研究

本项目当前只处理两类能力：

1. 生成怪物与通用玩家角色的 YOLO26 检测/分割训练集；
2. 用“自己的模板 + 局部分割 + 时序运动”持续锁定自己的角色。

地图背景识别、小地图路线规划、自动行走、攻击和按键控制不属于当前版本。项目只输出视觉坐标和跟踪状态。

素材下载流程参考了示例项目的 [`tools/mob_maker.py`](https://github.com/KenYu910645/MapleStoryAutoLevelUp/blob/main/tools/mob_maker.py)，模型接口采用 [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/)。原脚本把透明像素改成绿色，本项目保留透明通道以直接生成框和分割掩码。

## 为什么不能把“自己”直接作为 YOLO 类别

YOLO26 可以识别 `player_character`，但画面中的自己和路过玩家都属于同一视觉类别。将 `self_player` 作为训练类别会把衣服、发型和特效误当成永久身份，而且换装后容易失效。

当前运行链路把两件事分开：

```text
YOLO26-seg：怪物类别 + 通用玩家角色候选
                         ↓
自己的模板：角色身体、姓名牌或二者的多个姿态
                         ↓
局部搜索 + 分割：只在运动预测附近寻找并细化轮廓
                         ↓
时序追踪：短时遮挡使用预测，超过上限才丢失身份
```

这能处理三种常见情况：怪物遮挡自己、其他玩家短暂重叠、自己的攻击动画改变。若出现与自己外观完全相同的玩家，建议额外提供姓名牌模板；身份丢失后的全图重新捕获使用更高置信度阈值。

## 环境

当前工作区使用项目内虚拟环境：

```powershell
D:\maple_auto\.venv\Scripts\python.exe -m pip install --no-cache-dir -e ".[test]"
```

所有安装命令都使用 `--no-cache-dir`。验证环境：

```powershell
D:\maple_auto\.venv\Scripts\python.exe -c "import torch, ultralytics; print(torch.__version__, torch.cuda.is_available(), ultralytics.__version__)"
```

安装完成后应优先执行下列检查。它会同时构建 YOLO26n 检测和 YOLO26n-seg 分割网络，但不会下载权重：

```powershell
D:\maple_auto\.venv\Scripts\maple-verify.exe
```

如果提示找不到 `yolo26n.yaml` 或 `yolo26n-seg.yaml`，说明安装的 Ultralytics 版本尚不包含 YOLO26，需要升级该包。若 `cuda_available=False`，代码仍能用 CPU 运行，但训练前应按 PyTorch 官方安装页面为当前显卡驱动选择 CUDA 版本，不能把 CPU 测试速度当作最终性能。

Ultralytics 和 Matplotlib 的运行设置分别保存在项目内 `.ultralytics`、`.matplotlib`，不依赖用户配置目录。需要改变位置时设置 `MAPLE_ULTRALYTICS_CONFIG_DIR` 或 `MAPLE_MATPLOTLIB_CONFIG_DIR`。

## 1. 无人工下载与标注素材

默认从 MapleStory.io 的 GMS 65 资源下载 28 种怀旧服早期常见怪物，并下载一个已验证装备用例的完整角色动作归档。怪物名称来自 API，不靠文件名猜测；同名怪物优先选择最低 ID，避免选中活动副本；死亡动作默认排除；透明通道保留为精确标注依据。

```powershell
D:\maple_auto\.venv\Scripts\maple-assets.exe --asset-root data/assets
```

增加其他怪物时重复 `--mob`；增加角色装备用例时重复 `--character-loadout skin_id:item_id,item_id`：

```powershell
D:\maple_auto\.venv\Scripts\maple-assets.exe `
  --mob "Green Mushroom" `
  --mob "Horny Mushroom" `
  --mob "Slime" `
  --character-loadout "2000:1040002,1060002,1072005,1002943"
```

下载结果包括：

- `data/assets/mobs/<id>_<class_name>/*.png`：保留透明通道的动画帧；
- `data/assets/characters/player_character/*.png`：通用玩家角色；
- `data/assets/asset_registry.json`：来源、版本、怪物 ID、名称，以及每个文件的大小和 SHA-256 校验值。

API 媒体属于 Nexon；这些素材仅应用于本地探索性研究，使用和分发前需遵守相应条款。

## 2. 自动生成 YOLO26 训练集

分割训练集：

```powershell
D:\maple_auto\.venv\Scripts\maple-dataset.exe `
  --task segment `
  --asset-root data/assets `
  --output-root data/generated/entities_segment `
  --train-images 400 `
  --validation-images 100
```

检测训练集把 `--task segment` 改成 `--task detect`。程序自动完成缩放、翻转、亮度变化、多个对象叠放、遮挡后的可见区域计算，以及 YOLO 标注归一化。

当前不识别地图背景。没有提供 `--background-dir` 时只使用随机像素纹理；如已有不含角色、怪物的干净游戏截图，可把截图目录作为合成底图输入，但程序不会分析或标注地图：

```powershell
D:\maple_auto\.venv\Scripts\maple-dataset.exe `
  --background-dir D:\my_maple_screenshots `
  --output-root data/generated/entities_with_screenshots
```

不要直接使用仍含有怪物或玩家的普通截图作为底图，否则其中的实体没有标签，会变成错误负样本。

每次构建必须使用空目录，防止不同类别顺序的旧标签被混入新数据。

## 3. YOLO26 验证和训练

仅构建 YOLO26n-seg 网络结构，不下载权重、不训练：

```powershell
D:\maple_auto\.venv\Scripts\maple-train.exe `
  --data data/generated/entities_segment/data.yaml `
  --task segment `
  --architecture-only
```

正式训练：

```powershell
D:\maple_auto\.venv\Scripts\maple-train.exe `
  --data data/generated/entities_segment/data.yaml `
  --task segment `
  --model yolo26n-seg.pt `
  --epochs 100 `
  --batch 8 `
  --device 0
```

检测任务使用 `--task detect --model yolo26n.pt`。第一次使用 `.pt` 权重时，Ultralytics 会联网下载预训练权重。

使用 `.yaml` 从随机权重进行离线管线测试时，可以加 `--no-amp`，避免 Ultralytics 的自动混合精度自检尝试下载参考权重。正式 GPU 训练建议保留自动混合精度。

## 4. 持续跟踪自己的角色

从同一游戏分辨率的截图中保存 2 至 5 个模板，建议覆盖站立、行走、跳跃和攻击姿态。模板可以是带透明通道的角色身体，也可以是包含姓名牌的紧凑截图。运行时只读取屏幕并输出坐标，不发送按键：

```powershell
D:\maple_auto\.venv\Scripts\maple-track-self.exe `
  --template data/self_templates/stand.png `
  --template data/self_templates/attack.png `
  --region 320,180,1280,720 `
  --preview
```

输出字段：

- `tracked`：本帧模板匹配成功，坐标来自分割后的框；
- `predicted`：短时遮挡，坐标由速度预测，不能作为高风险动作的唯一依据；
- `lost`：遮挡超过上限，身份锁已清除；
- `feet`：角色脚底中心，后续用于平台判断和怪物距离，而不是使用外接框中心。

`maple_auto.inference.Yolo26EntityDetector` 会把 YOLO26 的检测和分割结果统一为同一种坐标结构；`find_nearest_monster` 排除 `player_character` 后，使用自己与怪物的脚底中心计算距离。当前垂直距离权重默认为 `1.5`，用于降低选择其他平台怪物的概率；这只是当前阶段的启发式规则，不是地图路线规划。

训练出权重后，可用只读监视器把 YOLO26 和身份跟踪组合起来：

```powershell
D:\maple_auto\.venv\Scripts\maple-monitor.exe `
  --model runs/entities/yolo26n_segment/weights/best.pt `
  --template data/self_templates/stand.png `
  --region 320,180,1280,720 `
  --preview
```

监视器仅输出自己和最近怪物的坐标，不包含按键控制。`--detect-every-frames 2` 让模板追踪每帧运行、YOLO26 每两帧运行一次，后续可以根据实测帧率调整。

## 数据集仍需要的真实校验

透明素材能够消除手工画框，但不能消除“合成到真实画面”的差距。训练前后至少应保留一组不参与训练的真实截图进行评估，重点覆盖：

- 名称、伤害数字、技能特效遮挡；
- 怪物与角色重叠；
- 其他玩家从身边经过；
- 窗口缩放、不同 UI 比例、暗色和高亮地图；
- 怪物死亡动画作为负样本，避免继续选中尸体。

这组真实截图可以通过模型伪标注后再人工抽查少量困难样本；它不需要重新逐帧手工标完整数据集。

## 测试

```powershell
D:\maple_auto\.venv\Scripts\python.exe -m pytest
```

测试覆盖素材命名与 ZIP 路径安全、检测/分割标签范围、旧数据集混入保护，以及角色移动、短时遮挡、身份丢失和远处相同外观玩家不抢占本地轨迹。

## 当前已验证基线

- 环境：Python 3.12.13、Ultralytics 8.4.116、PyTorch 2.13.0+cu132、OpenCV 5.0.0、RTX 5060；
- 源素材：28 种怪物共 247 帧、角色动作 4464 帧，全部可解码且具有透明通道；
- 合成数据：640×640 分割图 3000 张，其中训练 2400、验证 600，29 个类别共 11877 个实例；
- 标签检查：3000 张图片和 3000 个标签均可被 Ultralytics 解析，归一化坐标无越界，每类 382 至 440 个实例；
- 冒烟训练：29 类 YOLO26n-seg 随机初始化、320 分辨率、1 个 epoch 已在 RTX 5060 完整训练和验证；
- 预训练实验：官方 `yolo26n-seg.pt`、640 分辨率、批量大小 16、5 个 epoch 的墙钟时间为 555.995 秒；第 5 轮框 mAP50-95 为 0.60164，掩码 mAP50-95 为 0.54623；
- 推理：`runs/entities/yolo26n_segment_pretrained_5epochs/weights/best.pt` 能重新加载并返回标准化检测框及分割掩码；
- 自动测试：21 项通过。

随机初始化冒烟权重只用于验证训练管线，其验证 mAP 为 0。当前 5 轮预训练权重已在合成验证集上取得非零指标，但仍应加入真实游戏画面作为背景或伪标注样本，并用独立真实截图评估。完整实验记录见 `docs/training/yolo26n_segment_pretrained_5epochs.md`。

## 当前权重类别

当前 `runs/entities/yolo26n_segment_pretrained_5epochs/weights/best.pt` 的类别编号为：

```text
 0 axe_stump             10 green_mushroom       20 ribbon_pig
 1 blue_mushroom        11 horny_mushroom       21 shroom
 2 blue_snail           12 jr_necki             22 slime
 3 bubbling             13 jr_wraith            23 snail
 4 cold_eye             14 lupin                24 stump
 5 curse_eye            15 octopus              25 wild_boar
 6 dark_axe_stump       16 orange_mushroom      26 wraith
 7 dark_stump           17 pig                  27 zombie_lupin
 8 evil_eye             18 player_character     28 zombie_mushroom
 9 fire_boar            19 red_snail
```
