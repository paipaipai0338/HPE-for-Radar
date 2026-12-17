# 毫米波雷达人体骨骼关键点：从安装到交付 ONNX

这个项目把雷达观测转换为人体 17 个关节的三维坐标。首次接手时，只需运行两个 Python 文件。先用 `train.py` 读数据、训练和保存权重，再用 `export_onnx.py` 将权重转换为其他程序可以加载的 ONNX 模型。其余 Python 文件由这两个入口调用。

## 1. 先确认手上有什么

| 你拿到的材料 | 从哪里开始 | 最终得到什么 |
| --- | --- | --- |
| 源码、雷达数据、标定文件和对应的人体标注 | 按第 2～5 节安装并训练 | `best.pth` 和 `last.pth` |
| 源码和本项目训练生成的完整 `.pth` | 完成第 2 节，直接执行第 6 节 | 已通过数值对照的 `.onnx` |
| 已导出的 `.onnx`，需要了解输入格式 | 看第 6 节接口表 | 输入名称、形状、单位和取当前帧的方法 |

交付目录提供代码、默认配置、训练/验证组清单和坏帧清单。实际采集数据、人员标注、相机到雷达的标定文件以及已有训练权重，按需要从项目数据负责人处取得。

**选哪条路线？** 打开一个采集组。如果收到的是固件生成的 `PC/*.npy` 点云，用 `pc.yaml`。如果收到的是雷达 `Bin/*.bin` 二进制帧，用 `fft.yaml`。两者都有时可以分别训练，各自有一套权重。首次运行选其中一条走通即可。

| 常用词 | 在这个项目中指什么 |
| --- | --- |
| 帧、组、窗口 | 一帧是一次观测。一组是一次连续采集，例如 `20260708/group_011`。窗口是交给网络的一段连续输入；跨时间断点或人员轨迹断点会重新组窗。 |
| GT、标定、人员框 | GT 是相机给出的人体参考骨架。标定把相机坐标换到雷达坐标。训练时由 GT 给出人员位置，用于关联、裁剪以及计算预测误差。 |
| epoch、batch | 一个 epoch 是一轮训练。batch 是一次送入模型的窗口数，调小 batch 可降低显存占用。 |
| loss、MPJPE | loss 是优化器要减小的量。MPJPE 是预测关节与对应 GT 关节之间的平均三维距离。日志的 `window_mpjpe_cm` 单位为厘米，模型坐标单位为米。 |
| PTH、ONNX | PTH 是 PyTorch 训练检查点，含权重和训练状态。ONNX 是带固定输入输出约定的推理计算图。 |

## 2. 在新机器上安装环境

以下命令使用 **Linux x86_64、Bash、Python 3.10、NVIDIA GPU**。本项目的验证组合是 PyTorch 2.11.0 和 CUDA 12.8。先把交付目录复制到新机器，打开终端，进入包含本文件的那一层。后续命令均在这一层运行。示例中的 `/path/to/Delivery` 需替换为实际目录。

```bash
cd /path/to/Delivery
pwd
ls README.md requirements.txt train.py export_onnx.py configs
nvidia-smi
python3.10 --version
```

应能列出两个入口和两个 YAML 文件，看到显卡型号，以及 `Python 3.10.x`。若服务器已有管理员维护的 Python 3.10 虚拟环境，可直接激活它。新建独立环境的方法如下。以后重新打开终端时，只需再次进入交付目录并执行 `source` 那一行。

```bash
python3.10 -m venv "$HOME/radar-pose-venv"
source "$HOME/radar-pose-venv/bin/activate"
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
```

先从 CUDA 12.8 对应的官方包源安装 PyTorch，再由 `requirements.txt` 核对 CUDA 构建版本并安装数据处理和导出依赖。清单记录项目直接使用的包；联网安装时 pip 会下载相应的间接依赖。ONNX 校验使用 CPU 版 ONNX Runtime。[PyTorch 官方安装版本表](https://pytorch.org/get-started/previous-versions/)

```bash
python - <<'PY'
import sys, torch, numpy, scipy, yaml, einops, onnx, onnxruntime
print("Python:", sys.executable)
print("PyTorch:", torch.__version__, "CUDA runtime:", torch.version.cuda)
print("GPU available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "BF16:", torch.cuda.is_bf16_supported())
print("ONNX:", onnx.__version__, "Runtime:", onnxruntime.__version__)
PY
```

运行 GPU 训练时，预期看到 `GPU available: True`。若 `BF16: False`，后面的训练命令加 `--precision FP32`。如果只做 FFT 路线，现在可以直接进入第 3 节。

### 点云路线额外安装一次 CUDA 扩展

P4Transformer 的采样和邻域查询使用 `pointnet2_ops`。点云训练和从点云 PTH 导出时都会导入这个扩展。它需要与目标机器的 Python、PyTorch、CUDA 和 GPU 架构匹配。请在**刚才的虚拟环境**里操作。优先使用团队为相同平台构建的 wheel；下面的路径替换为实际收到的文件。

```bash
python -m pip install --no-deps /path/to/pointnet2_ops-3.0.0-cp310-cp310-linux_x86_64.whl
```

只有源码时，可按以下步骤在目标 GPU 机器编译。需先具备 Git、C++ 编译器和包含 `nvcc` 的 CUDA 12.8 Toolkit。运行 `nvidia-smi` 能看见 GPU，运行 `nvcc --version` 能查到编译工具版本。下列命令在一个新建的临时目录下载固定版本，以 GPU 0 的计算能力作为编译目标。原版构建脚本会覆盖这个设置，因此命令同时调整该脚本的一行。多种架构混用的集群应针对实际运行的 GPU 架构构建。

```bash
git --version
c++ --version
nvcc --version
python -m pip install setuptools wheel ninja
POINTNET_BUILD=$(mktemp -d)
git clone https://github.com/erikwijmans/Pointnet2_PyTorch.git "$POINTNET_BUILD/source"
git -C "$POINTNET_BUILD/source" checkout b5ceb6d9ca0467ea34beb81023f96ee82228f626
(
  set -e
  cd "$POINTNET_BUILD/source/pointnet2_ops_lib"
  python - <<'PY'
from pathlib import Path
import torch
major, minor = torch.cuda.get_device_capability(0)
p = Path("setup.py")
old = 'os.environ["TORCH_CUDA_ARCH_LIST"] = "3.7+PTX;5.0;6.0;6.1;6.2;7.0;7.5"'
s = p.read_text()
assert s.count(old) == 1, "请核对上面的源码提交号"
p.write_text(s.replace(old, f'os.environ["TORCH_CUDA_ARCH_LIST"] = "{major}.{minor}"'))
PY
  python -m pip install --no-build-isolation --no-deps .
)
```

编译或安装 wheel 后执行下列检查。期望输出 `pointnet2_ops OK`。再运行训练入口的帮助命令，终端应列出 `--config`、`--device` 等选项。[Pointnet2_PyTorch 扩展源码](https://github.com/erikwijmans/Pointnet2_PyTorch/tree/b5ceb6d9ca0467ea34beb81023f96ee82228f626/pointnet2_ops_lib)

```bash
python -c "import torch; import pointnet2_ops._ext; print('pointnet2_ops OK')"
python train.py --help
python export_onnx.py --help
```

## 3. 准备数据，改对两个路径

假设数据放在 `/data/radar`。下面是一个组的相对目录，保留其中的中文、空格和大小写。训练点云需要 PC、GT 和标定；训练 FFT 需要 Bin、GT 和标定。

```text
/data/radar/
└── 20260708/
    ├── calib/
    │   ├── extrinsic_img_to_radar_high.npz
    │   └── extrinsic_img_to_radar_low.npz
    └── data_collection/group_011/
        ├── dpct高位机/PC/             每帧一个 .npy，原始点列为 XYZ、速度、功率、标记
        ├── dpct高位机/Bin/            每帧一个项目格式的雷达 .bin
        └── camera results/smoothed 3D/  每帧一个 COCO17 标注 .pkl
```

散帧以时间戳命名，格式为「秒_纳秒.扩展名」。GT 数组形状为 `[人数,17,3]`，单人也可为 `[17,3]`。两份标定 NPZ 均需包含 `R_est` 和 `t_est`。如果交接的是打包数据，对应目录应同时包含帧包（`frames.pcpack`、`frames.binpack` 或 `frames.gtpack`）及其 `frames_index.npz`。搬迁时应成对复制。

1. 用文本编辑器打开所选路线的 `configs/pc.yaml` 或 `configs/fft.yaml`。
2. 找到顶层 `data` 下的 `root_path`，改为日期目录的**上一级**，例如 `/data/radar`。
3. 如果另有存放打包数据的 SSD，把 `packed_data_root` 改为其日期目录的上一级。只有一份数据时可写 `null`。修改已有字段时保留缩进。两条路线都要运行时，两份 YAML 都要改。
4. 打开 `data2datasets/data description.json`。默认训练从 `train` 取组，验证从 `val` 取组。字段 `date` 和 `person_id` 是字符串，`valid_group` 是组名列表。沿用原始数据就使用随包清单；使用自己的数据时，分别列出真实存在的训练组和验证组，同一日期的同一组只能出现一次。

可用以下命令核对当前选中的配置和划分。要检查 FFT，把第一行的文件名改为 `configs/fft.yaml`。目录不存在时先修正路径或挂载；此检查只验证根目录和清单，下一节会实际读取样本。

```bash
python - configs/pc.yaml <<'PY'
from pathlib import Path
import sys, yaml
from data2datasets.load_json import get_meta_info
cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
for key in ("root_path", "packed_data_root"):
    path = cfg["data"].get(key)
    print(key, path, "目录存在" if path and Path(path).is_dir() else "未设置或不存在")
for split in ("train", "val"):
    rows = [r for records in get_meta_info(mode=split).values() for r in records]
    groups = [r["date"] + "/" + g for r in rows for g in r["valid_group"]]
    print(split, "组数", len(groups), "示例", groups[:3])
PY
```

随交付清单运行上面的命令，应看到 train 504 组、val 221 组。这是清单登记数；实际可用窗口数还取决于文件是否齐全、时间是否连续以及标注是否通过质量检查。

## 4. 第一次只跑一个窗口

先做小测试，检查「读数据 → 计算一次梯度 → 验证 → 写出权重」能否走通。下面以点云为例。选 FFT 时，将 `configs/pc.yaml` 换为 `configs/fft.yaml`，输出目录换为 `outputs/smoke_fft`。如果没有示例组，用上一步列出的本机实际组替换 `20260708/group_011`。

```bash
python train.py --config configs/pc.yaml --device cuda:0 \
  --groups 20260708/group_011 --epochs 1 --train-steps 1 \
  --max-windows-per-group 1 --batch-size 1 --workers 0 \
  --output outputs/smoke_pc
ls -lh outputs/smoke_pc/best.pth outputs/smoke_pc/last.pth
```

成功时终端先后出现 `train batches=1/1`、`val batches=1/1`，输出目录有两个 PTH 文件。程序需要先遍历该组、构建轨迹和窗口，第一行 batch 日志可能要等一会儿。这里的 `--groups` 会同时覆盖训练组和验证组，所以这个结果只用来检查程序能运行。重复试跑请换一个新的输出目录。想立刻检查导出，可以直接把第 6 节的输入换成这里生成的 `best.pth`。

## 5. 正式训练、验证和中断恢复

正式训练时去掉第 4 节用于限量的参数，让程序使用 JSON 的独立 train/val 划分。下面选一条执行。每个 epoch 的验证结束后，程序更新 `last.pth`；验证损失刷新历史最低值时更新 `best.pth`。

```bash
# 固件点云
python train.py --config configs/pc.yaml --device cuda:0 --output outputs/pc

# FFT 谱体
python train.py --config configs/fft.yaml --device cuda:0 --output outputs/fft
```

| 设置 | 点云默认值 | FFT 默认值 | 什么时候改 |
| --- | --- | --- | --- |
| 模型 | P4Transformer | ResNet3D | 选择对应 YAML 即可 |
| 时间和采样 | 16 帧窗口，每帧另累积 3 帧历史，200 点/人/帧，窗口步长 1 | 当前 BIN 加 6 帧雷达历史形成一个谱体，窗口步长 8 | 与输入和导出形状有关，首次使用保留默认值 |
| 训练轮数 | 300 | 100 | 临时添加 `--epochs 5` 可运行 5 轮 |
| 每批窗口数 | 64 | 64 | 显存不足先试 `--batch-size 4`，再试 1 |
| 数据加载进程数 | 8 | 8 | 查找数据报错时用 `--workers 0`，异常会直接出现在主进程 |
| 精度 | BF16 | BF16 | 显卡不支持时加 `--precision FP32` |
| 训练损失 | 关节位置误差 | 关节位置误差，加权重 0.2 的骨长误差 | 验证和选择最佳权重时，两条默认配置都使用关节位置误差 |

**只验证已有权重**（FFT 同理替换 YAML 和 PTH）。输出 JSON 中 `windows` 是实际参与计算的窗口数；`window_mpjpe_cm` 按窗口统计，`unique_mpjpe_cm` 对重叠窗口中同一轨迹的同一帧先汇总。比较不同训练结果时，使用同一份数据划分和同一个指标。

```bash
python train.py --config configs/pc.yaml --stage val \
  --checkpoint outputs/pc/best.pth --device cuda:0
```

**恢复中断的训练。** 使用该路线原来的配置、最近完成一轮的 `last.pth`，并指定一个新目录。例如原计划 300 轮，运行到第 80 轮中断，下例会恢复优化器和学习率调度器，从下一轮继续到第 300 轮。`--epochs` 是总轮数。恢复前保留原目录的 `best.pth`；新目录只有在打破原最佳验证成绩后才会生成新的 `best.pth`。

```bash
python train.py --config configs/pc.yaml --resume --checkpoint outputs/pc/last.pth \
  --epochs 300 --device cuda:0 --output outputs/pc_resumed
```

## 6. 将 PTH 转成 ONNX，并确认可以读取

从本项目生成的完整检查点导出。导出器从 PTH 还原模型结构和训练配置，严格加载参数，在 CPU 上生成 opset 20 的图，随后比较 ONNX Runtime 与 PyTorch 输出。该步骤使用构造的模型输入，无需重新挂载训练数据。选择尚未使用的输出文件名可保留先前导出的版本。

```bash
python export_onnx.py outputs/pc/best.pth outputs/pc/pose.onnx
# FFT 路线使用这一条
python export_onnx.py outputs/fft/best.pth outputs/fft/pose.onnx
```

成功标志为末行 `Validated P4Transformer: ...` 或 `Validated ResNet3D: ...`。点云导出用 batch 1 和 3 检查动态批量；FFT 用两个不同的有效人员框检查输出。数值对照容差均为相对和绝对误差 `1e-4`。这项校验检查导出实现的一致性，模型预测精度看第 5 节验证结果。

| 默认模型接口 | 输入 | 输出和取值方式 |
| --- | --- | --- |
| 点云 | `points` float32，形状 `[B,16,200,5]`，最后一维为 X、Y、Z、速度、功率。`mask` bool，形状 `[B,16,200]`，有效点为真。每个 B 是独立的单人窗口。 | `pose` 形状 `[B,16,1,17,3]`。当前帧取 `pose[:, -1, 0]`。 |
| FFT | `spectrum` float32，形状 `[1,1,70,64,64,32]`，由 DPK 预处理生成。70 个通道含 64 个多普勒通道和 6 个历史差分通道。`bbox` float32，形状 `[1,1,1,6]`，值为同一雷达坐标系下的 `xmin,ymin,zmin,xmax,ymax,zmax`，单位米。 | `pose` 形状 `[1,1,1,17,3]`。一次传一个有效人员框，取 `pose[0,0,0]` 得到 17 行 XYZ。 |

坐标为高位雷达坐标，单位米。关节编号从 0 开始，对应鼻、左眼、右眼、左耳、右耳、左肩、右肩、左肘、右肘、左腕、右腕、左髋、右髋、左膝、右膝、左踝、右踝。接入采集程序时，上游需要提供同样的裁剪、时间窗、特征顺序或谱体与人员框。

下面的命令会实际加载模型并打印接口，可把输出连同 ONNX 一起给接入方。FFT 路线替换首行的文件路径。

```bash
python - outputs/pc/pose.onnx <<'PY'
import sys
import onnxruntime as ort
session = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"])
for title, values in [("输入", session.get_inputs()), ("输出", session.get_outputs())]:
    for value in values:
        print(title, value.name, value.type, value.shape)
PY
```

### 6.1 固件点云的三框离线后处理

导出点云 ONNX 后，可用 [postprocess_pc.py](postprocess_pc.py) 将一个采集组的模型输出转换为连续轨迹上的 MoCap21 骨架。每个窗口用同一模型预测三种裁框。30 cm 标准框的 Keeper 决定有效输出帧和髋中心，随后融合重叠窗口的预测，利用同一轨迹的前后帧平滑姿态并修正骨架几何。这个接口用于录制完成后的离线回放。

1. **逐帧裁框。** 上游先同步高位雷达点云、人物框和轨迹 ID。对场景筛选后的当帧点云，在每侧外扩 30 cm 的人物框内统计总点数、动点数（原始点的 tag 接近 1），保留总点数至少 10 的人。将当前帧与同段前 3 帧的场内点云按时间拼接，对本帧所有有效人物一次调用 `frame_points, frame_counts = crop_inputs(accumulated, boxes)`。传入的 `boxes[K,6]` 是**尚未外扩**的高位雷达框，顺序为 XYZ 最小值、XYZ 最大值，单位米。函数按 22、30、38 cm 的顺序裁框，每框采样 200 点。
2. **按人物帧拼接。** 将各帧返回值沿第一维拼成 `points[N,3,200,5]`、`counts[N,3]`。为每行填入整数观测 `obs[N,5]`，依次为从 0 起的雷达帧号、轨迹 ID、帧内人物槽位、当帧标准框总点数、当帧标准框动点数。这里的后两列取自第 1 步累积前的计数；`counts` 记录的是各框累积后、采样前的点数。
3. **按组运行。** `time_ns[F]` 包含所有雷达帧的递增整数纳秒时间戳，`reset[F]` 在同步缺失或上游历史重置时置真，`rotation[3,3]` 为高位雷达到重力坐标系的旋转矩阵。相邻帧间隔超出 90–260 ms 时自动断窗。每段连续 19 帧后产生第一个 16 帧模型窗口，再按步长 1 滑动。

在交付根目录加载第 6 节导出的点云模型，将上面准备好的数组传入：

```python
import onnxruntime as ort
from postprocess_pc import crop_inputs, postprocess_pc

session = ort.InferenceSession("outputs/pc/pose.onnx", providers=["CPUExecutionProvider"])

def predict(points, mask):
    return session.run(["pose"], {"points": points, "mask": mask})[0]

keys, poses = postprocess_pc(points, counts, obs, time_ns, reset, rotation, predict)
```

已有预测缓存时，最后一个参数可直接传入按**轨迹 ID、窗口末帧**递增排列的预测序列。每个窗口保留三框的完整 16 帧输出，形状为 `[3,16,1,17,3]`，坐标为高位雷达系下的 COCO17 绝对坐标（米）。返回的 `keys[M,3]` 逐行标识雷达帧号、轨迹 ID 和人物槽位，`poses[M,21,3]` 为对应的高位雷达系 MoCap21 骨架（米）。7.1 自测报告的固件点云成绩采用单框 Keeper 口径。

## 7. 按文件查找实现

表中路径均相对于交付根目录。排查时可沿同一条链查找：训练入口读取配置，Dataset 生成单人窗口，预处理组装 batch，模型生成姿态，损失函数将姿态和 GT 对比，训练入口写入权重。

| 入口、配置、清单 | 用途 |
| --- | --- |
| `train.py` | 解析命令行，构建训练和验证集，创建模型与 AdamW 优化器，执行训练、验证、续训和保存检查点。 |
| `export_onnx.py` | 从检查点还原网络。为点云采样提供可导出的算子，或为 FFT 构建单人框输入，并在保存前校验 ONNX。 |
| `postprocess_pc.py` | 固件点云三框裁剪、Keeper、双向平滑与骨架修正。接入示例见第 6.1 节。 |
| `requirements.txt` | 第 2 节所用的 Python 直接依赖及版本。GPU 驱动和点云编译扩展按同节安装。 |
| `configs/pc.yaml`、`configs/fft.yaml` | 分别定义两条路线的数据位置、时间窗口、输入、增强、训练轮数、精度和损失。 |
| `data2datasets/data description.json` | 列出 train/val 的人员编号、日期和组。迁移同一数据集通常只改 YAML 中的数据根目录。 |
| `data2datasets/bad_bin_frames.json` | 已知二进制坏帧记录。Dataset 初始化时加载，读取 BIN 时按日期、组、传感器与帧名检查。 |
| `.gitignore` | 标明 Git 应忽略的本地训练输出、缓存、权重和 ONNX 文件；手工交接模型时要另外复制。 |

| 数据与预处理脚本 | 负责的环节 |
| --- | --- |
| `data2datasets/load_json.py` | 读取人员与组的划分，检查日期格式、重复组和跨集合冲突。 |
| `data2datasets/segmented_dataset.py` | 两条路线共用的 Dataset。定位帧和标定，按时间对齐，过滤异常骨架并关联人员轨迹，从连续轨迹取窗口。数据存在却没有可训练窗口时先查这里。 |
| `data2datasets/alignment_cache.py` | 识别散帧或打包索引，读取并核对对齐缓存。默认路线有可复用缓存时优先使用，否则 Dataset 计算对齐。 |
| `preprocess/radarprocess.py` | 定义雷达参数，处理 BIN 字节、距离维 FFT 和雷达坐标相关计算。原始雷达帧格式问题查这里。 |
| `preprocess/radarpreprocess_skyrelay.py` | 实现信号处理的底层算子，包括窗函数、多普勒处理与角度峰提取；DPK 前端调用这些算子。 |
| `preprocess/dpk_spectra.py` | 将当前帧的多普勒观测和历史差分观测转换为 XYZ 体素功率。 |
| `preprocess/dpk_input.py` | 组织 7 帧雷达历史，计算或读取 `cache/dpk/` 中的稀疏谱体，再组装送入网络的 70 通道张量。首次运行需计算，后续相同窗口可复用。 |
| `preprocess/gtprocess.py` | 读取参考骨架以及根据关节坐标计算人员三维包围框。 |
| `preprocess/actionprocess.py` | 根据骨架几何判定姿态；在本项目的数据筛选中用于判断俯卧。 |

| 模型、损失与骨架定义 | 负责的环节 |
| --- | --- |
| `models/P4Transformer/P4Transformer.py` | 点云主网络，对单人点云窗口提取时空特征并回归每帧关节。 |
| `models/P4Transformer/model_config.yaml` | 点云网络的层数、邻域、特征维度等结构参数。 |
| `models/P4Transformer/pointnet2_utils.py` | 包装点采样、邻域查询和特征分组的 CUDA 操作，连接 `pointnet2_ops._ext`。 |
| `models/P4Transformer/transformer_helper.py` | 点云网络使用的注意力、前馈层和 Transformer 模块。 |
| `models/utils/pytorch_utils.py` | 点云算子封装使用的 PyTorch 辅助层和特征处理函数。 |
| `models/ResNet3D/ResNet3D.py` | 从完整谱体和人员框提取局部特征，经过三维卷积残差网络输出骨架。 |
| `models/ResNet3D/model_config.yaml` | 规定谱体通道数、卷积通道与步长、空间范围和人员裁剪尺寸。 |
| `models/ResNet3D/roi_align.py` | 根据人员框对谱体做三维插值裁剪，将局部预测坐标恢复到场景坐标。 |
| `metrics/pose.py` | 实现关节位置误差和骨长误差，供训练和验证调用。 |
| `utils/COCO.py` | 定义默认 17 个关节的顺序和骨架连接；接入可视化程序时以此为准。 |
| `utils/MOCAP21.py` | 定义 21 点骨架及 COCO 到 21 点的转换，供可选骨架格式使用。 |
| `utils/skeleton.py` | 按骨架格式统一提供关节名称、连接和根关节索引。 |

| 训练辅助脚本 | 负责的环节 |
| --- | --- |
| `run/utils/load_config.py` | 打开并解析 YAML，检查配置文件是否存在及顶层格式。 |
| `run/utils/build_model.py` | 按模型名加载对应的结构 YAML 和 Python 类，实例化网络。 |
| `run/utils/model_init.py` | 从头训练时初始化模型参数。 |
| `run/utils/set_seed.py` | 设置随机种子，供训练入口控制随机初始化和采样。 |
| `run/utils/get_cosine_schedule_with_warmup.py` | 生成先预热后按余弦变化的学习率调度。 |
| `run/utils/segmented_pipeline.py` | 将单人样本组成 batch，准备模型输入、人员框、掩码和 GT；FFT 路线在这里接入 DPK 张量。 |
| `run/utils/process_one_epoch.py` | 提供点云坐标变换、人员框扰动、采样、骨架格式与数值精度辅助函数。实际 epoch 循环在 `train.py`。 |

如另行收到配套技术文档，可按编号查阅：**4.1 设计说明书**解释算法和输入输出，**5.1 关键实验历程**说明历史版本和选择依据，**7.1 自测试报告**说明冻结权重的评价口径。这里的单窗口测试用于迁移验通；核对报告成绩还需使用报告指定的权重、样本和计分流程。

## 8. 常见卡点

| 现象 | 先做什么 |
| --- | --- |
| `ModuleNotFoundError` | 看报错中缺少的包名。执行 `python -m pip --version`，检查它和第 2 节输出的 Python 是否属于同一虚拟环境，再执行依赖安装步骤。 |
| `pointnet2_ops._ext` 导入失败、`undefined symbol` 或 `no kernel image` | 检查当前 PyTorch/CUDA 版本和 GPU 的计算能力。更换过 PyTorch 或 GPU 架构时，用本机环境重新执行第 2 节的扩展编译与导入检查。 |
| `CUDA is unavailable` | 在实际运行训练的终端执行 `nvidia-smi` 和第 2 节的 Python 检查；容器或作业调度环境需分配 GPU。 |
| `no usable single-track windows` | 先检查对应 split 是否有本机真实存在的组，再检查日期下的两份标定、数据与 GT 的文件名和内容。用第 4 节的单组命令查看切段和过滤原因。点云需同一人连续 19 帧，FFT 需当前帧及同段的 6 帧历史。 |
| 训练显存不足或加载进程报错 | 先加 `--batch-size 1 --workers 0` 定位。该组合通过后，逐步提高 batch 和 workers。 |
| `FileExistsError` | 训练要求新输出目录。换一个 `--output`；恢复训练时用 `--resume --checkpoint` 从旧目录读取，向新目录写入。 |
| 导出提示缺少 `segmented_config` 或 `segmented_model_config` | 检查输入是否为本交付版生成的完整检查点。只含参数字典的文件缺少导出器重建网络所需的配置。 |
| ONNX 接入报维度或类型错误 | 运行第 6 节的接口打印命令，逐项核对名称、维度、float32/bool 类型。点云的 B 表示单人窗口数；FFT 每次只接受一个场景谱体和一个人员框。 |
