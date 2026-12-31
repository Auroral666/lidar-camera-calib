# lidar-camera-calib

**相机、激光雷达与 4D 毫米波雷达内外参联合标定工具箱**（支持大广角 **8 项有理畸变相机内参标定**、**无目标自然道路激光雷达-相机外参标定**、**双激光雷达外参配准**以及**无目标 4D 毫米波雷达-激光雷达外参配准**）。

- **完全独立无外部基准依赖**：仅需棋盘格图像（或拍摄视频）与室外静止录制的 ROS1 `.bag` 数据，从零完成内参与多传感器外参求解。
- **相机内参标定**：张正友单应性初值 + 两阶段 Levenberg-Marquardt 优化（5 项预优化 → 8 项有理畸变精修）+ 径向无极点/单调性/边缘往返物理有效性三检；自动兼容**图片文件夹**与**视频文件流式抽帧**。
- **无目标雷达-相机外参**：静止多帧中值降噪，提取激光雷达 3D 深度跳变轮廓与高反射路面标线，与图像多尺度梯度/亮对比度响应场进行由粗到精 L-BFGS-B 解析梯度对齐。
- **双激光雷达外参**：三尺度鲁棒 Cauchy 加权 Point-to-Plane ICP + 未降采样原始点云加权 SVD 闭式精修，支持多站点 `SO(3)` 共识融合与全传感器外参链自动派生。
- **4D 毫米波雷达-激光雷达外参**：静态多普勒与强度去噪 + 多帧空间持续性体素聚合 + 无先验粗偏航搜索与多尺度 Cauchy 鲁棒点到面配准。

详细数学推导与图文说明请参阅：**[docs/原理.md](./docs/原理.md)**

---

## 标定效果展示

### 1. 无目标激光雷达 → 相机外参标定前后对比
![标定前后对比图](./outputs/内外参联合标定结果/投影对比结果/initial_vs_calibrated_scene_a.jpg)

### 2. 三传感器联合标定双雷达融合投影（主雷达 + 副雷达 → 相机画面）
![双雷达融合投影图](./outputs/内外参联合标定结果/投影对比结果/dual_lidar_camera_fusion.jpg)

### 3. 无目标 4D 毫米波雷达 → 主激光雷达外参配准对比
![毫米波与激光雷达俯视配准对比图](./outputs/内外参联合标定结果/投影对比结果/radar_altos_v4_bev_compare.png)

---

## 目录结构

```text
lidar-camera-calib/
├── scripts/                      # Windows 一键启动脚本目录
│   ├── 一键内外参标定.cmd         # 总入口：串联内参 + 外参联合标定
│   ├── 开始内参标定.cmd           # 单独运行相机内参标定（支持图片目录或视频）
│   └── 开始外参标定.cmd           # 单独运行外参标定（自动加载最新自标定内参）
├── config/
│   └── intrinsic_config.json     # 相机内参标定配置（输入路径、棋盘格规格、抽帧间隔）
├── src/
│   ├── common/                   # 公共底层模块（ROS1 bag 读取、特征对齐、ICP 配准）
│   ├── intrinsic/                # 相机内参标定源码（8 项有理畸变模型 + 物理校验）
│   ├── extrinsic/
│   │   ├── lidar_camera/         # 主激光雷达 → 相机无目标外参标定
│   │   ├── lidar_lidar/          # 副激光雷达 → 主激光雷达外参配准
│   │   └── radar_lidar/          # 4D 毫米波雷达 → 主激光雷达无目标外参配准
│   └── pipeline/                 # 联合标定编排（run_all.py）与统一导出（combined_export.py）
├── data/                         # 输入数据目录（仓库仅保留空目录结构）
│   ├── chessboard_images/        # 放入棋盘格标定图片（或在配置中直接指向标定视频）
│   └── bags/                     # 放入多站点静止录制的未压缩 ROS1 .bag 文件
├── outputs/
│   ├── 内参标定结果/              # 单独内参标定结果
│   ├── 外参标定结果/              # 单独外参标定结果
│   └── 内外参联合标定结果/        # 联合标定汇总 calibration_result.json 与投影对比图
├── docs/
│   ├── 原理.md                   # 内外参标定准备材料清单与数学原理说明
│   └── assets/                   # 原理说明配图
├── requirements.txt              # Python 依赖清单
└── LICENSE                       # MIT 开源许可证
```

---

## 环境安装

需要 **Python 3.10+**，安装依赖：

```bash
pip install -r requirements.txt
```

> 若系统中有多个 Python 环境，可通过环境变量 `CALIB_PYTHON` 指定解释器路径，或在项目根目录创建 `.venv` 虚拟环境，`scripts/` 下的启动脚本会自动识别。

---

## 快速使用

### 1. 准备输入数据
- **相机内参数据**：将棋盘格照片放入 `data/chessboard_images/`（或直接准备一段拍摄棋盘格的 `.mp4/.mov` 视频），并在 `config/intrinsic_config.json` 中核对内角点行列数 `board_cols`、`board_rows` 与方格边长 `square_size_mm`。
- **多传感器外参数据**：将多站点静止录制的 ROS1 `.bag` 文件放入 `data/bags/`。

### 2. 运行标定

**方式一：Windows 脚本一键运行**
- **内外参全流程联合标定**：双击 `scripts\一键内外参标定.cmd`（支持加 `--check` 参数仅做启动与数据检查）
- **仅标定相机内参**：双击 `scripts\开始内参标定.cmd`
- **仅标定多传感器外参**：双击 `scripts\开始外参标定.cmd`

**方式二：命令行直接调用（支持直接传入视频自动抽帧标定内参）**
```bash
# 从图片目录标定内参
python src/intrinsic/cli.py --config config/intrinsic_config.json

# 从拍摄的棋盘格视频自动抽帧标定内参（不在磁盘生成临时图片）
python src/intrinsic/cli.py --video path/to/chessboard.mp4 --cols 11 --rows 8 --square-mm 15 --interval 0.5 --output outputs/video_intrinsic --no-publish

# 单独运行 4D 毫米波雷达 → 主激光雷达无目标外参标定
python src/extrinsic/radar_lidar/calibrate.py

# 运行全流程联合标定（内参 + 雷达-相机外参 + 双激光外参 + 毫米波-激光外参）
python src/pipeline/run_all.py
```

### 3. 输出结果说明
联合标定完成后，统一按标准 JSON 格式输出至 `outputs/内外参联合标定结果/calibration_result.json`，包含：
- `camera`：全画幅与 ROI 分辨率下的内参矩阵 `K` 及 8 项有理畸变系数 `D`；
- `independent_transforms_to_em4`：各传感器相对中心枢纽雷达的独立变换矩阵；
- `all_pairwise_transforms`：所有已标定传感器之间的双向 `4 × 4` 齐次外参变换矩阵（列向量右乘约定：`p_target = T_target_from_source @ p_source`，平移单位：米）。
