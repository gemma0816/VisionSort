# VisionSort | RGB-D 工件吸取点筛选

基于睿抗国赛视觉系统创新赛道的视觉方案优化，融合 RGB-D 深度感知、实例分割与点云平面拟合，实现机器人吸取点筛选与抓取位置优化。

本项目为独立实现，非赛事官方项目。输入对齐彩色图、毫米深度图、相机内参和可选实例掩膜，输出相机坐标系下的平面候选点和法向，或明确拒绝原因。无需机械臂、模型权重或 GPU。

![8 个合成场景](docs/benchmark.png)

白十字表示检测框中心，绿圈表示候选接触区，橙色文字表示拒绝。图为合成深度示意。反光用错误深度条带模拟，遮挡用第二深度层模拟。

## 运行

Python 3.10+，在仓库根目录执行：

~~~sh
python -m venv .venv
# Windows PowerShell
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python demo.py
.venv/Scripts/python -m unittest discover -s tests -v
~~~

Linux 和 macOS 将 .venv/Scripts/python 换为 .venv/bin/python。结果在 outputs/。仓库附带[一次完整运行记录](docs/results.json)。

## 与原中心点方案比较

合成平面 Z 真值 600 mm，随机种子 0。比较的是同一平面的 Z，不代表横向误差或实机成功率。

|场景|单点 Z / mm|处理结果|
|---|---:|---|
|完整平面|599.67|600.00|
|中心空洞|缺失|移至有效区，600.00|
|反光条带|1050|剔除错误层，600.00|
|遮挡|450|混合深度，拒绝|
|圆锥|530|已知圆锥默认拒绝|
|斜面|600|倾角超限|
|窄条|599.66|接触区不足|
|深度全失|缺失|有效数据不足|

## 五个处理环节

1. **实例分割**。默认 HSV 分色加连通域，适合背景简单、分离的彩色工件。同色接触会合并，反光可能分裂实例。复杂场景可直接输入外部实例分割模型的逐物体掩膜。没有捆绑训练模型。
2. **区域统计**。在每个掩膜内过滤非有限值和量程外读数，计算中位数及 MAD。默认保留偏差不超过 max(4.5 mm, 3.5 × 1.4826 × MAD) 的像素。
3. **三维重建**。使用光轴深度 Z，X=(u−cx)Z/fx，Y=(v−cy)Z/fy。相机系向右、向下、向前。要求已去畸变、同步并对齐。不能把沿射线距离直接当 Z。
4. **平面估计**。96 次三点 RANSAC 后两轮 SVD 正交拟合。默认残差上限 1.5 mm，平面支持像素占整个掩膜至少 68%，法向相对光轴倾角不超过 12°。
5. **接触检查**。在平面内点图上做欧氏距离变换，选择远离缺失区和边缘的位置。按透视投影估算吸盘半径 8 mm 加余量 2 mm 的覆盖范围。用候选射线与平面交点求三维位置，不在空洞上补点。阈值见 vision.py 的 Policy，均为演示参数。

## 接入自己的相机或模型

~~~python
import numpy as np
# bgr: H×W×3 uint8，depth_mm: H×W 数值数组，0 或 NaN 表示无效
# masks: N×H×W 二值数组，kinds: N 个 Unicode 字符串
np.savez("frame.npz", bgr=bgr, depth_mm=depth_mm,
         intrinsics=[fx, fy, cx, cy], masks=masks, kinds=["cube", "cylinder", "cone"])
~~~

类别数必须与掩膜数相等。省略 masks 和 kinds 时使用 HSV 后端。执行 python demo.py --frame frame.npz --out outputs/frame01。结果按输入顺序排列。valid 为真时读取 uv、xyz_camera_mm、normal_camera 和 footprint_px；否则读取 reason。法向朝相机。不要把相机坐标直接发给机器人。

**局限**：默认后端不识别形状。明确标为 cone 的工件保守拒绝，未知曲面依赖平面检验，不能保证所有锥顶都被发现。大面积遮挡物可能成为主平面。没有验证密封、材质、重心、手眼外参、工具偏置、碰撞或可达性。仅供离线候选筛选，不提供运动指令。实测应按工件记录误接受率、拒绝率、定位误差与实际吸取结果。

## 三人协作

见 [贡献指南](CONTRIBUTING.md)。MIT 授权仅覆盖本仓库原创实现和合成样例。未包含竞赛课件、厂商 SDK 或第三方模型。
