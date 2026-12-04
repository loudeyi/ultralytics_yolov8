# FPV 4 类目标检测训练与纯 INT8 RKNN 导出工作区

本目录用于 FPV 视角 4 类障碍物检测模型（`0: person`, `1: pole`, `2: car`, `3: wire`）的数据集构建、多卡微调训练、PyTorch 对比评测，以及适配 RK3588 NPU 的 `480×640` 纯 INT8 `.rknn` 模型导出与仿真验证。

---

## 1. 目录结构与保留资产

```text
/home/eav-nanjin/hzh_ws/ultralytics_yolov8/
├── baselines/
│   ├── baseline_v8s_train4.pt     # 微调基座权重（当前最稳起点，严禁覆盖）
│   └── baseline_v8n_train6.pt     # 历史轻量版基座权重
├── dataset/                       # 原始未划分数据集（images/ + labels/）
├── datasets/                      # 划分后的基准训练/验证集（train=9,436 张, val=1,080 张）
├── datasets_exp9/                 # Exp9 增强训练集（11,372 张，含过采样与近杆裁切增强）
├── video_test_suite/              # 真实场景视频评测集（8.0 FPV / 1226 夜间难负样本等）
├── runs/detect/
│   └── exp9_ref_ft_fpv1203/       # 当前最优实验产出（Exp9）
│       ├── weights/
│       │   ├── best.pt                        # 最优 PyTorch 权重
│       │   ├── last.pt                        # 末轮权重
│       │   ├── exp9_480x640.onnx              # 9 输出 RKNN 专用 ONNX
│       │   └── exp9_uva_yolov8s_480x640_int8.rknn  # 纯 INT8 量化模型
│       ├── args.yaml / results.csv / 曲线图表
├── log/                           # 训练、建库、评测、导出日志统一归档目录
│   ├── exp9_dataset.log
│   ├── exp9_train.log
│   ├── exp9_eval.log
│   └── exp9_export_rknn.log
├── splitdata.py                   # 按视频/时间组防泄漏切分 dataset -> datasets
├── build_exp9_dataset.py          # 构建 Exp9 增强训练集（过采样 + 近杆/截断杆裁切）
├── train_exp9.py                  # 双卡 RTX A6000 微调训练脚本
├── eval_exp9.py                   # 480×640 多维 PyTorch 对比评测（val + 真机视频）
├── export_rknn_exp9.py            # 300 张分层校准 + 纯 INT8 RKNN 量化与仿真验证
└── ultralytics/                   # 本地定制 YOLOv8（支持 tal_topk / fp_hard_weight / rknn 导出）
    └── cfg/datasets/
        ├── data.yaml
        └── data_exp9.yaml
```

> 历史备查文件：`yolov8n.pt`、`yolov8n.onnx`、`4_16.pt`、框架原始文档 `RKOPT_README.md` / `RKOPT_README.zh-CN.md`。

---

## 2. 运行环境准备

本工作区使用 `miniforge3` 下的 3 个环境分工执行，且必须导出 `PYTHONPATH` 确保加载本地定制版 `ultralytics`（DDP 子进程不会自动继承脚本目录）：

```bash
cd /home/eav-nanjin/hzh_ws/ultralytics_yolov8
export PYTHONPATH=/home/eav-nanjin/hzh_ws/ultralytics_yolov8

TORCH24=/home/eav-nanjin/miniforge3/envs/torch24/bin/python   # 数据处理 / DDP 训练 / PyTorch 评测
TORCH13=/home/eav-nanjin/miniforge3/envs/torch13/bin/python   # 导出 RKNN 专用 9 输出 ONNX
RKNN_PY=/home/eav-nanjin/miniforge3/envs/rknn/bin/python      # 纯 INT8 RKNN 量化与仿真验证
```

---

## 3. 完整训练与导出流程（5 步）

### 第一步：准备与切分数据
- 新增标注图片（`0: person`, `1: pole`, `2: car`, `3: wire`，纯背景图配空 `.txt`）可直接按 `9:1`（同一视频/连拍序列同组切分）放入 `datasets/train/` 与 `datasets/val/`，或放入 `dataset/` 后使用 `splitdata.py` 自动按组防泄漏切分：
  ```bash
  $TORCH24 splitdata.py
  ```

### 第二步：构建增强训练集
`build_exp9_dataset.py` 会软链全部 `datasets/train` 样本，并做三项增强：
1. 对指定前缀的新同域实拍图（如 `fpv_20261203_`）做 **3× 过采样**，防止新数据在全量池中被稀释；
2. 对含超近杆（`cls=1` 且 `bh >= 0.70`）的样本做 **2× 过采样**；
3. 按 `1600/992` 比例从中等杆样本裁切生成 **700 张近杆（`near`）+ 500 张边缘截断杆（`trunc`）** 增强图。

```bash
$TORCH24 build_exp9_dataset.py 2>&1 | tee log/exp9_dataset.log
```

### 第三步：双卡基座微调训练（约 25 分钟）
基于 `baselines/baseline_v8s_train4.pt` 采用验证过最优的 **40 ep 小学习率余弦退火** 配方（`batch=64, imgsz=640, SGD, lr0=0.0015, lrf=0.05, cos_lr=True, close_mosaic=15, box=6.0, cls=1.6, tal_topk=16, fp_neg_weight=1.1, fp_hard_weight=1.2, fp_person_bg_mult=1.4`）：

```bash
$TORCH24 train_exp9.py > log/exp9_train.log 2>&1
```

### 第四步：PyTorch 多维度门禁评测
按推理实际规格 `imgsz=(480, 640)`、`iou=0.50` 与部署阈值（`person=0.58 / pole=0.55 / car=0.50 / wire=0.65`）对比 `REF_train4` 与新模型，重点核验四项：
1. `ALL VAL (1080)` 与 `OLD INDEPENDENT VAL (1058)`（确保老场景不退化，空背景 `bgFP=0`）；
2. `NEW 8.0 FPV VAL (22)`（验证新域召回/精度提升）；
3. `fpv80_0824_part00` 近杆连续稳定性与闪烁次数；
4. `video_input_2025_12_26_10_08_13.mp4` 夜间难负样本误检（目标 0 误检）。

```bash
$TORCH24 eval_exp9.py > log/exp9_eval.log 2>&1
```

### 第五步：导出 9 输出 ONNX 与纯 INT8 RKNN + 仿真验证
先用 `torch13` 导出 `480×640` 9 输出 ONNX（仅需这一小段导出），再用 `rknn` 环境构建 300 张分层校准集（混入 8.0 FPV、`fpv_20261203_*` 正负样本、近杆、夜间及 `1226` 难负样本）执行纯 INT8 量化并运行仿真器：

```bash
$TORCH13 -c '
import shutil; from pathlib import Path; from ultralytics import YOLO
w = Path("runs/detect/exp9_ref_ft_fpv1203/weights")
tmp = Path("/tmp/exp9_export_tmp.pt"); shutil.copy2(w / "best.pt", tmp)
YOLO(str(tmp)).export(format="rknn", imgsz=(480, 640))
shutil.move("/tmp/exp9_export_tmp.onnx", str(w / "exp9_480x640.onnx"))
tmp.unlink()
' > log/exp9_export_rknn.log 2>&1

$RKNN_PY export_rknn_exp9.py >> log/exp9_export_rknn.log 2>&1
```

---

## 4. 复用模板开展新实验（以 `exp10` 为例）

下次新增数据后，直接复制并替换实验名即可，无需修改框架代码：
1. 将新数据按前缀（如 `fpv_2026xxxx_*`）放入 `datasets/train` 和 `datasets/val`（10% 按组切分）；
2. 复制 `build_exp9_dataset.py`、`ultralytics/cfg/datasets/data_exp9.yaml`、`train_exp9.py`、`eval_exp9.py`、`export_rknn_exp9.py` 为 `exp10` 版本，更新：
   - 新图过采样前缀（`fpv_2026xxxx_`）与目标目录 `datasets_exp10`；
   - 训练实验名 `name="exp10_..."` 及输出日志文件名 `log/exp10_*.log`；
   - `export_rknn_exp10.py` 中的校准集新图匹配规则与输出 `.rknn` 路径。
3. 依次运行第 3 节步骤 2–5 即可产出经过仿真验证的新版纯 INT8 模型。

---

## 5. Exp9 基准参考指标（`480×640`）

| 评估维度 | `REF_train4` | `Exp9 (PyTorch)` | `Exp9 (INT8 仿真)` |
| :--- | :---: | :---: | :---: |
| 新增 8.0 FPV Val (22 张) `P/Pole/Car/Wire` 召回 | 26.3% / 25.0% / 33.3% / 0.0% | **57.9% / 100.0% / 100.0% / 75.0%** | **12/19 / 8/8 / 9/9 / 6/8** (`bgFP=0`) |
| 旧独立 Val (1,058 张) `P/Pole/Car` 召回 | 43.0% / 78.9% / 90.7% | **63.2% / 90.0% / 96.8%** | `very_near>=0.70` @0.55=**91.9%** |
| `fpv80_0824_part00` 近杆帧数 / 闪烁 | 87f / flk 58 | **409f / flk 80** | `51f` 抽样 Near@55=**33/51**, medC=**0.642** |
| `1226` 夜间难负样本误检 | Pole=2 | **0 FP** | **0 FP** |

---

## 6. 训练侧关键注意事项

1. **务必导出 `PYTHONPATH`**：DDP 多卡训练时若未设置 `PYTHONPATH=/home/eav-nanjin/hzh_ws/ultralytics_yolov8`，子进程会回落到系统 `site-packages` 中的旧版 `ultralytics` 并报 `not a valid YOLO argument`。
2. **GPU 设备选择**：框架内 `select_device` 会以 `--device` 参数覆盖环境变量；双卡固定用 `device="0,1"`，单卡按 `nvidia-smi` 空闲情况显式传 `device="0"` 或 `device="1"`。
3. **坚持从基座短周期微调**：从 `baselines/baseline_v8s_train4.pt` 进行 40–60 轮小学习率余弦微调（确保关闭过早早停、走完 `close_mosaic`）明显优于从头重训或大周期配小 `patience`。
4. **纯 INT8 校准与日志规范**：RKNN 导出统一使用 `480×640` 纯 INT8（`asymmetric_quantized-8`），校准集必须包含空背景与 `1226` 夜间难负样本防板端误检；所有建库/训练/评测/导出日志统一保存在 `log/`。
