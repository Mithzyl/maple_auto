# 冒险岛怪物与角色视觉研究

本项目的视觉层目标包括：

1. 生成怪物与通用玩家角色的 YOLO26 检测/分割训练集；
2. 用“局部分割 + 时序运动”持续锁定自己的角色，并根据当前帧怪物检测计算每只怪物到自己的距离。

最终目标是在确认同一平台后左右移动，并在怪物进入攻击范围时自动攻击。当前阶段以跨平台功能链路开发为验收重点，已经实现只读的实体识别、自己的身份锁定和当前帧怪物距离测算；真实截图检测精度作为已知限制记录，但不阻塞后续功能开发。怪物轨迹、平台判定、路线规划、自动行走、攻击决策和按键控制均不在当前运行链路中。

素材下载流程参考了示例项目的 [`tools/mob_maker.py`](https://github.com/KenYu910645/MapleStoryAutoLevelUp/blob/main/tools/mob_maker.py)，模型接口采用 [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/)。原脚本把透明像素改成绿色，本项目保留透明通道以直接生成框和分割掩码。

## 为什么不能把“自己”直接作为 YOLO 类别

YOLO26 可以识别 `player_character`，但画面中的自己和路过玩家都属于同一视觉类别。将 `self_player` 作为训练类别会把衣服、发型和特效误当成永久身份，而且换装后容易失效。

当前运行链路把通用识别和身份跟踪分开：

```text
具体类别 YOLO26-seg：怪物类别 + 通用玩家候选
通用 YOLO26-detect：player + monster 的真实画面候选
                         │
                         ├─ 自己的模板 + 局部分割 + 时序运动：锁定自己的身份
                         │
                         └─ 当前帧同类别重叠框去重：保留怪物实测框
                                                ↓
                         计算每只怪物与自己脚点之间的距离
```

这能处理三种常见情况：怪物遮挡自己、其他玩家短暂重叠、自己的攻击动画改变。若出现与自己外观完全相同的玩家，建议额外提供姓名牌模板；身份丢失后的全图重新捕获使用更高置信度阈值。

## 环境

当前工作区使用项目内虚拟环境：

```powershell
D:\maple_auto\.venv\Scripts\python.exe -m pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple -e ".[test,ui]"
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

项目以 Windows 游戏运行环境为最终目标，同时在 macOS 上完成数据准备、CPU/MPS 训练、离线推理和视觉链路开发。命令行参数和 `pathlib` 路径处理保持跨平台；Windows 使用 `.venv\Scripts\*.exe`，macOS 使用 `.venv/bin/*`。屏幕区域 `--region left,top,width,height` 取决于操作系统缩放、窗口位置和游戏分辨率，不能直接在两台机器之间复用。

### 阶段1：PyQt 离线分析界面

阶段1已经提供跨平台 PyQt 图形界面，用于在没有游戏客户端的 macOS 上继续开发，也用于把同一套离线验证流程交付到 Windows。启动界面：

```powershell
D:\maple_auto\.venv\Scripts\maple-ui.exe
```

macOS 使用：

```bash
.venv/bin/python -m pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple -e ".[test,ui]"
.venv/bin/maple-ui
```

当前界面支持：

- 选择单张截图、按文件名排序的截图目录或视频作为离线输入；
- 设置最大分析帧数，未填写时仍有 10000 帧安全上限，避免误选长视频后无限占用资源；
- 选择 YOLO 权重和“自动”、CPU、Apple MPS、CUDA 0 设备，并配置置信度、图像尺寸和同类重复框交并比阈值；
- 可选添加多个自己的角色姿态模板；没有模板时仍可检查通用玩家与怪物检测；
- 右侧始终显示 HP、MP 和经验值状态、占位百分比及进度条；左侧可分别配置未来 HP/MP 恢复动作的启用开关和触发阈值，默认均为 50%；
- 在后台线程逐帧推理，界面保持可响应；停止按钮采用协作式取消，在当前推理帧结束后停止；
- 只保留最新一帧预览和实体表格，不在内存中累计全部标注画面；视频句柄在完成、失败或取消后都会释放。

HP、MP 和经验值显示不受动作开关影响，当前统一显示“等待资源识别接入”，尚未调用已经存在的 HUD 识别函数。HP/MP 恢复动作默认关闭；勾选和修改阈值只保留在当前界面控件中，不会启动恢复策略或发送按键。经验值只用于观察，不提供恢复物品动作。阶段1界面仍不读取实时游戏窗口、不发送按键。Windows 游戏客户区捕获、DPI、窗口尺寸校准和按键函数属于后续 UI 接入；因此当前界面中的图片和视频尺寸可以变化，但未来实时运行必须以实际客户区坐标为准。

本机已用 15 轮通用检测权重在 CPU 上完成 PyQt 后台线程的真实单帧联调：界面正常结束并展示 18 个当前帧实体。该数字只用于证明“选择输入—后台推理—预览与表格更新”的功能链路，不是模型精度指标。

## 1. 数据来源与用途

### MapleStory.io 透明素材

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

### Roboflow 真实游戏画面

透明素材不能覆盖真实地图、伤害数字、技能特效、宠物、UI 和不同换装人物，因此使用下列公开数据集作为补充来源。Roboflow 页面标注的许可证均为 CC BY 4.0，但游戏画面的底层素材权利仍属于 Nexon；本项目只将其用于本地研究，不重新分发合并后的图片数据。

| 数据集 | 页面规模与类别 | 当前用途 | 当前状态 |
|---|---|---|---|
| [`maplestory_monster`](https://universe.roboflow.com/maplestory-8odi3/maplestory_monster) | v10 共 830 张；`player`、`monster` | 当前优先训练的通用实体检测模型 | 已下载、完整审查并完成 15 轮训练与离线距离测试 |
| [`keaizhou`](https://universe.roboflow.com/maplestory-8odi3/keaizhou) | 本地 v2 导出 9855 张；`player`、`monster` | 扩大换装人物、密集怪物和技能特效覆盖 | 已下载并完整审计；需准备为纯检测数据 |
| [`kezhou`](https://universe.roboflow.com/maplebuddy/kezhou) | 本地 v14 导出 6810 张；`player`、`monster` | 数据来源对照 | 已下载并审计；原始来源帧全部包含在 `keaizhou` 中，不重复训练 |
| [`Classic Maplestory`](https://universe.roboflow.com/maplestory-object-detection/classic-maplestory) | 100 张；`Player`、`Mob`、`Rope`、`Item`、`Platform`、`Portal` | 后续地图结构、绳索、平台和传送点研究 | 候选，当前阶段不使用 |

2026-08-10 的抽查从 `maplestory_monster` 与 `keaizhou` 各取 12 张公开原图和标注预览：24 张均为实际游戏或视频画面，覆盖不同地图、换装、怪物密度和特效；未发现完全重复图片，64 位差分感知哈希也没有距离不大于 5 的近重复对。人物与怪物标注整体对应正确，已知限制是部分画面带视频黑边或 UI、少量框偏松，并且只有通用二分类。

`maplestory_monster` v10 的完整审查结果为：训练、验证、测试分别有 592、119、119 张图片，所有图片都有标签；共 6043 个 `monster` 和 263 个 `player` 实例；跨集合精确重复为 0。差分感知哈希报告 264 对高度相似的跨集合连续视频帧，因此验证指标可能偏乐观，仍需保留独立真实截图评估。

四个本地数据集的实测数量、重复来源分析、epoch 建议和 Windows 训练命令见 [`docs/training/four_dataset_training_plan.md`](docs/training/four_dataset_training_plan.md)。

该导出实际混有 31 个边界框和 6275 个分割多边形，并非纯边界框数据。Ultralytics 会跳过同一文件内混用两种格式的图片；正式检测训练前使用项目命令把多边形收缩为框并去掉 3 个重复检测框，原始下载保持不变。模型职责保持分离：

- `maplestory_monster` 等外部数据训练独立的 `player/monster` 通用检测模型；
- MapleStory.io 透明素材继续训练具体怪物类别与 `player_character` 的分割模型；
- 自己与其他玩家不拆成两个 YOLO 类别，而是在通用人物候选上通过模板和时序身份锁区分。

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

从 Roboflow 下载的 `maplestory_monster` v10 YOLO26 数据包放在独立目录，例如 `data/external/maplestory_monster_v10`。训练前先检查其 `data.yaml` 仍然只有 `player` 和 `monster` 两类：

```powershell
D:\maple_auto\.venv\Scripts\maple-audit-dataset.exe `
  --data data\external\maplestory_monster_v10\data.yaml `
  --expected-class player `
  --expected-class monster
```

审查命令会验证图片可解码、每张图片有对应标签、类别编号以及归一化框或多边形合法，并拒绝训练集、验证集或测试集之间的完全重复图片；感知哈希近重复只列入报告供人工复核，不自动删除文件。将混合标注准备为纯检测数据：

```powershell
D:\maple_auto\.venv\Scripts\maple-prepare-detection-dataset.exe `
  --data data\external\maplestory_monster_v10\data.yaml `
  --output data\prepared\maplestory_monster_v10_detect
```

输出目录必须不存在，避免覆盖已经用于训练的数据。命令复制图片、把多边形转换为外接框、裁正仍与图像相交的越界框、删除完全不可见的框和转换后重复框，但不会修改原始下载。多个已准备数据集可使用 `maple-combine-detection-datasets` 生成不重复复制图片的联合 YAML；完整命令见四数据集训练方案。然后执行训练：

```powershell
D:\maple_auto\.venv\Scripts\maple-train.exe `
  --data data\prepared\maplestory_monster_v10_detect\data.yaml `
  --task detect `
  --model yolo26n.pt `
  --epochs 15 `
  --image-size 640 `
  --batch 8 `
  --workers 0 `
  --device cpu `
  --no-amp `
  --project runs\entities `
  --name yolo26n_detect_maplestory_monster_v10_cpu
```

macOS 对应命令把入口改为 `.venv/bin/maple-train`、路径分隔符改为 `/`。本机 Apple M4 使用完整规范化数据、YOLO26n detect、640 分辨率、批量大小 8、`workers=0` 的 1 轮 CPU 墙钟时间为 `157.34` 秒；训练主体加首次验证约 `0.036` 小时。15 轮预计约 32 至 40 分钟，实际取决于温控和同时运行的程序。

当前阶段选择目标检测模型（object detection），因为脚点和距离只依赖边界框，检测模型计算量较小，而且能稳定消费规范化后的全部样本。具体怪物类别和局部掩码继续使用现有 29 类 YOLO26n-seg；等外部数据统一为可靠多边形并建立独立验证集后，再训练通用 `player/monster` 分割模型。

MPS 可用性与启动进程有关：Codex 沙箱中的 PyTorch 进程报告不可用并会回退 CPU，但用户终端完成的 15 轮训练在 `args.yaml` 中记录为 `device: mps`。训练前应在实际启动训练的同一终端检查 `torch.backends.mps.is_available()`；运行目录名称不能作为设备证据。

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

`maple_auto.inference.Yolo26EntityDetector` 会把 YOLO26 的检测和分割结果统一为同一种坐标结构；距离计算会排除 `player` 和 `player_character`，再使用自己与当前帧怪物的脚底中心计算距离。当前垂直距离权重默认为 `1.5`，用于降低选择其他平台怪物的概率；这只是当前阶段的启发式规则，不是地图路线规划。

训练出权重后，可用只读监视器把 YOLO26 和身份跟踪组合起来：

```powershell
D:\maple_auto\.venv\Scripts\maple-monitor.exe `
  --model runs/entities/yolo26n_detect_maplestory_monster_v10_cpu_15epochs-2/weights/best.pt `
  --template data/self_templates/stand.png `
  --region 320,180,1280,720 `
  --confidence 0.25 `
  --duplicate-iou-threshold 0.7 `
  --attack-range-pixels 180 `
  --preview
```

macOS 离线开发或屏幕测试使用相同参数语义：

```bash
.venv/bin/maple-monitor \
  --model runs/entities/yolo26n_detect_maplestory_monster_v10_cpu_15epochs-2/weights/best.pt \
  --template data/self_templates/stand.png \
  --region 320,180,1280,720 \
  --confidence 0.25 \
  --duplicate-iou-threshold 0.7 \
  --attack-range-pixels 180 \
  --preview
```

监视器不包含按键控制。YOLO26 默认每帧运行，`--duplicate-iou-threshold 0.7` 会按类别保留置信度最高的重叠框。可以用 `--detect-every-frames` 降低检测频率，但跳过的帧会明确输出零只怪物和空距离，不会复用或预测旧框。`--attack-range-pixels` 只输出距离是否进入指定范围，不会触发攻击。

每次 JSON 输出包含：

- `own_player_status`、`own_player_feet`：自己的身份状态和脚点；
- `monster_count`、`monsters_with_distance`：当前检测帧的怪物数，以及每只怪物的类别、置信度、脚点、水平、垂直和加权距离；
- `nearest_monster_*`：当前加权距离最近的怪物及其距离，不包含跨帧轨迹编号；
- `attack_range_pixels`、`is_within_attack_range`：可选距离阈值和只读范围判断；
- `detector_ran`：本帧是否实际运行了 YOLO；为 `false` 时怪物和距离字段为空。

垂直距离权重只能降低选中其他高度怪物的概率，不能证明怪物与自己处于同一平台。平台判定必须使用后续的地形或运动约束模块。

2026-08-10 使用 15 轮权重完成了离线距离检查。两张“民俗”截图在分别执行全图重新捕获时置信度为 `1.0000` 和 `0.9436`；一段 20 帧数据集视频需要“技能特效姿态”和“无特效姿态”两个模板，之后自己的角色 20 帧均保持 `tracked`。单个带特效模板会在特效消失后漂移，因此实际运行至少需要站立、移动和攻击等多个姿态模板。

同一段怪物密集序列在检测置信度 `0.25` 下重新使用无状态距离链路测试：自己的角色 20/20 帧锁定；20/20 帧都有当前怪物和距离；平均原始实体检测数为 `23.85`，同类交并比（IoU）`0.7` 去重后平均怪物数为 `20.55`；最近怪物的加权距离范围为 `231.20` 至 `486.32` 像素。持久化怪物轨迹数和背景旧预测框均为 `0`。这解决了旧轨迹漂移，证明当前帧距离功能链路可以继续开发；当前权重对三张独立真实截图的泛化问题留待后续数据迭代，不作为本阶段功能阻塞项。

### HP/MP/经验值检测状态

当前已经实现第一条 Windows 只读链路：按窗口标题和进程名定位 `Maplestory_Classic`，通过 `GetClientRect`、`ClientToScreen` 和窗口 DPI 获取物理客户区，再用 `mss` 保存一帧或直接计算 HP（生命值）、MP（魔法值）和 EXP（经验值）颜色条比例。桌面捕获无法读取被其他窗口覆盖的游戏内容，因此窗口最小化或不在前台时会明确失败，不会把覆盖窗口误识别为 HUD。

当前固定配置 `configs/hud/maplestory_classic_2732x1536.yaml` 只支持本机已校准的 `2732×1536` 物理客户区；游戏逻辑分辨率是 `1366×768`，Windows 显示器缩放为 200%，因此桌面捕获的长宽均为逻辑分辨率的 2 倍。实测 `HP 398/398`、`MP 820/820`、`EXP 56.86%` 的画面分别输出 `1.0`、`1.0`、`0.5652`。

程序输出的 `210/210` 和 `130/230` 是颜色条像素宽度，不是游戏数值：HUD 配置提供状态条内部总宽度，HSV 颜色掩码统计从左侧连续填充的列数。界面文字 `398/398`、`820/820` 和 `56.86%` 当前由人工读取，仅用于校验颜色条结果；仓库尚未实现 OCR。自动锚点重定位、多分辨率配置、OCR、连续监视、物品策略和按键输入仍未实现。

```powershell
# 保存一张前台游戏客户区截图；不会发送按键
D:\maple_auto\.venv\Scripts\python.exe -m maple_auto.cli.capture_window `
  --output data\external\live_capture\maplestory_client.png

# 读取一张保存图片；省略 --image 时读取当前前台游戏客户区
D:\maple_auto\.venv\Scripts\python.exe -m maple_auto.cli.read_resources `
  --hud-profile configs\hud\maplestory_classic_2732x1536.yaml `
  --image data\external\live_capture\maplestory_client.png
```

安装刷新后也可以使用 `maple-capture-window.exe` 和 `maple-read-resources.exe`。HP 或 MP 连续低于 50% 后使用恢复物品的状态机、经验值升级回零、窗口尺寸与 DPI、失败保护和分阶段验收见 [`docs/hud_resource_detection_design.md`](docs/hud_resource_detection_design.md)。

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

测试覆盖素材命名与 ZIP 路径安全、检测/分割标签范围、旧数据集混入保护、角色移动、短时遮挡、身份丢失、远处相同外观玩家不抢占自己的身份，以及当前帧怪物去重、玩家排除、距离排序、跳帧不复用旧目标、资源状态始终显示和 HP/MP 恢复动作阈值默认为 50%。

## 当前已验证基线

- 本机环境：Apple Silicon macOS、Python 3.11、Ultralytics 8.4.117、PyTorch 2.13.0、OpenCV 5.0.0；
- 源素材：28 种怪物共 247 帧、角色动作 4464 帧，全部可解码且具有透明通道；
- 合成数据：640×640 分割图 3000 张，其中训练 2400、验证 600，29 个类别共 11877 个实例；
- 标签检查：3000 张图片和 3000 个标签均可被 Ultralytics 解析，归一化坐标无越界，每类 382 至 440 个实例；
- 本机 CPU 训练：官方 `yolo26n-seg.pt`、320 分辨率、批量大小 8、数据加载进程 0、5 个 epoch，墙钟时间约 0.361 小时；
- 本机合成验证指标：框 mAP50 `0.42269`、框 mAP50-95 `0.36584`、掩码 mAP50 `0.42166`、掩码 mAP50-95 `0.30826`；
- 本机权重：`runs/entities/yolo26n_segment_macos_cpu_dev_5epochs/weights/best.pt`，SHA-256 为 `c26b8c64b90bcab0f79e636abc09078c63c7683b30b033d13d62cab70b6cc5e2`；
- 通用检测数据：830 张图、6306 个原始实例；规范化后 6303 个纯检测实例，Ultralytics 扫描训练/验证数据均为 `0 corrupt`；
- 通用检测 CPU 单轮基准：YOLO26n detect、640 分辨率、批量大小 8、数据加载进程 0，墙钟时间 `157.34` 秒；
- 通用检测 15 轮权重：`runs/entities/yolo26n_detect_maplestory_monster_v10_cpu_15epochs-2/weights/best.pt`，训练配置实际为 MPS、批量大小 16；验证集框 mAP50 `0.83728`、mAP50-95 `0.57023`；
- 独立测试集合指标：框 mAP50 `0.85482`、mAP50-95 `0.61862`；`monster` 和 `player` 的 mAP50-95 分别为 `0.64524`、`0.59199`。由于存在跨集合近重复视频帧，这些数字可能偏乐观；
- 15 轮最佳权重 SHA-256：`7e41e0914271d7b7b75fe26dc33bbaf9fb48ef1f051c0f0c938e5a0f16de7f81`；
- 三张对话真实截图在置信度 `0.25` 下均无检测；降至 `0.05` 后只得到战斗截图底部 UI 的两个低置信度 `player` 误检，实际人物和怪物仍漏检；该结果记录为后续数据迭代基线，不阻塞当前功能链路开发；
- 自己的双姿态模板可稳定通过 20 帧测试；无状态距离链路把持久化怪物轨迹和预测旧框降为 `0`，20/20 帧均输出当前怪物距离；当前主要风险转为真实截图漏检和误检，尚不能用于攻击条件。
- Windows 前台客户区单帧捕获已经通过 `Maplestory_Classic` 实机验证；`2732×1536` 固定 HUD 配置读取 HP `1.0`、MP `1.0`、EXP `0.5652`，EXP 与界面 `56.86%` 相差约 `0.34` 个百分点。连续监视、自动定位、OCR、资源不足状态和物品策略尚未实现。

当前 5 轮预训练权重已在合成验证集上取得非零指标，但仍应加入真实游戏画面并用独立截图评估。`docs/training/yolo26n_segment_pretrained_5epochs.md` 是原项目 Windows/RTX 5060 的参考实验记录，不代表这台 Mac 的本机结果。

## 当前权重类别

当前 `runs/entities/yolo26n_segment_macos_cpu_dev_5epochs/weights/best.pt` 的类别编号为：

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
