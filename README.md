# 毫米波雷达骨骼关键点训练与 ONNX 导出

两条路线都从原始训练组构建单人窗口，预测 COCO 17 个关节在高位雷达坐标系中的三维位置，单位为米。

| 路线 | 训练输入 | 模型 | 配置 |
| --- | --- | --- | --- |
| 固件点云 | 每人连续 16 帧，每帧再累积 3 帧历史，采样 200 点 | P4Transformer | `configs/pc.yaml` |
| FFT 谱体 | 当前 BIN 与 6 帧连续历史生成 70 通道 DPK 体素，使用人员框裁剪 | ResNet3D | `configs/fft.yaml` |

## 环境与数据

验证环境为 Linux、Python 3.10、PyTorch 2.11 和 CUDA 12.8。安装与驱动匹配的 PyTorch，再安装以下 Python 包。点云训练还需为相同 PyTorch/CUDA 环境编译安装 Pointnet2_PyTorch 的 `pointnet2_ops` 扩展。

```bash
python -m pip install numpy scipy pyyaml einops onnx onnxruntime
```

在对应 YAML 里设置 `data.root_path`，使用打包数据时另设 `data.packed_data_root`。训练和验证按 `data2datasets/data description.json` 中的日期和组别划分。数据按以下结构提供，点云和 BIN 分别用于各自的路线。

```text
数据根目录/日期/
  calib/extrinsic_img_to_radar_high.npz
  calib/extrinsic_img_to_radar_low.npz
  data_collection/group_XXX/
    dpct高位机/PC/
    dpct高位机/Bin/
    camera results/smoothed 3D/
```

## 训练与导出

从交付目录执行。选择所需路线，每次训练指定新的输出目录。训练按验证损失保存 `best.pth`，按最新轮次保存 `last.pth`。权重文件同时记录模型结构和训练配置，导出时据此还原网络。

```bash
python train.py --config configs/pc.yaml --output outputs/pc
python export_onnx.py outputs/pc/best.pth outputs/pc/pose.onnx

python train.py --config configs/fft.yaml --output outputs/fft
python export_onnx.py outputs/fft/best.pth outputs/fft/pose.onnx
```

导出使用 ONNX opset 20，执行图结构检查并在 CPU 上比较 ONNX Runtime 与 PyTorch 输出，容差为 `rtol=1e-4, atol=1e-4`。

| 路线 | ONNX 输入 | ONNX 输出 |
| --- | --- | --- |
| 点云 | `points` float32 [B,16,200,5]，依次为 XYZ、速度、功率。`mask` bool [B,16,200] | `pose` [B,16,1,17,3]，B 为单人窗口数 |
| FFT | `spectrum` float32 [1,1,70,64,64,32]，`bbox` float32 [1,1,1,6]，依次为 XYZ 下界和上界 | `pose` [1,1,1,17,3]，每次输入一个有效人员框 |

ONNX 的输入从预处理完成的点云窗口或 DPK 谱体开始。对应的组帧、采样、谱体计算和训练时人员框生成位于 `data2datasets/`、`preprocess/` 和 `run/utils/segmented_pipeline.py`。
