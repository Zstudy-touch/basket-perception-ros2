# 篮筐三维感知系统（手机离线采集 + ROS 2 回放）

把手机拍的篮筐画面，还原成 `base_link` 坐标系下的三维坐标，并对每次结果显式标注
**可信（MEASURED）** 或 **不可信（INVALID）**，同时给出不可信的具体物理原因。

这是"运动载体视角的篮筐三维定位"任务的实现。核心主张不是"检测得多准"，而是
**系统知道自己什么时候不知道**——每条 `INVALID` 都对应一个可量化、可回放的判据。

## 1. 一句话方案

单目手机视频 → YOLOv8 检测框给出候选区域 → 框内椭圆拟合 → **长轴定距离、中心定方位** →
时间中值抑制内外缘跳动 → `tf2` 变换到 `base_link` → 三态判定 → 发布 `BasketTarget`。

不使用深度、不使用双目、不使用相机 SDK。唯一的尺度来源是**现场实测的篮圈外径 0.495 m**。

## 2. 为什么是这套方案

### 2.1 为什么用单目而不是 RGB-D

| 方案 | 优势 | 否决理由 |
|---|---|---|
| RGB-D 直接读篮圈深度 | 无需已知尺寸 | 篮圈是细圆管，结构光在细结构边缘产生大量空洞与飞点；目标深度的有效率不足以支撑逐帧输出 |
| 双目立体 | 有真实尺度 | 需要硬件同步与基线标定；本项目只有单目手机 |
| **单目 + 已知外径** | 零额外硬件，尺度由实测保证 | 尺度依赖测量精度，且无法区分"远而大"与"近而小" |

选择单目的直接原因：它把"硬件不确定性"换成了"几何不确定性"，而几何不确定性可以用
可解释的判据拦截。硬件不确定性不行——深度读错了，系统不会知道自己错了。

### 2.2 几何解算：三步分解

篮圈是外径已知的圆环，单目观测下"近而小"与"远而大"在图像上不可区分，尺度只能由已知尺寸提供。
解算因此拆成三步，每步只承担一件事，可以单独检验。

**第一步 · 尺度。** 检测框紧贴篮圈外缘，故框的轴对齐包围矩形四条边各与投影椭圆相切，
切点正是四条边的中点；满足"四边中点都在椭圆上"的椭圆唯一，半轴即 `(w/2, h/2)`。
长轴方向不受倾斜影响（`a = f·R / z`），于是

```
z = fx · R / (w/2)，   R = 0.2475 m（外径）
```

**第二步 · 方位。** 框中心即圆心的投影，代入针孔模型得横向与竖直分量：

```
x = (u_c − cx0) · z / fx      y = (v_c − cy0) · z / fy
```

**第三步 · 姿态与自洽性。** 对拟合椭圆做 IPPE PnP，取姿态 `rvec` 与"投影椭圆 vs 观测椭圆"
的参数残差。**距离不取 PnP 的解**：77° 侧视下 PnP 的距离解是病态的，实测与解析解中位偏差
2.1%、P90 6.5%，且两解随帧交替，是逐帧跳变的直接来源。

三步共用同一个前提：**长轴水平**。滚转角 θ 下包围盒宽为 `2a·√(cos²θ + r²sin²θ)`，
`w/2` 会大于真实半轴、距离被低估。本段视频长轴偏离水平中位 2.0°、P90 4.7°，误差可忽略；
换拍摄姿态必须重新确认。

**为什么尺度取框宽而不取拟合长轴**——实测 1203 帧对比：

| 指标 | 椭圆拟合 | 框构造 |
|---|---|---|
| 实测帧占比 | 73.4% | **90.1%** |
| 连续实测对 \|Δz\| 中位 | 8.7 mm | **7.7 mm** |
| 连续实测对 \|Δz\| 95 分位 | 60.0 mm | 67.4 mm |
| 横向抖动 \|Δx\| 中位（450 帧） | 19.8 mm | **11.5 mm** |

覆盖率提升 17 个百分点，纵向抖动持平，横向抖动几乎减半。代价是 P95 略升 8 mm（框无亚像素
细化），远小于拟合偶发"锁到篮圈内部小轮廓、轴长偏小 30%"的代价。
构造的精确性另有独立验证：拟合长轴与包围盒宽之比实测 **1.001**（中位）；框宽相邻帧相对
变化 1.018（P90 1.054），而拟合长轴是 1.048（P90 1.340）。

椭圆拟合仍然保留，但只在没有检测框时作为兜底（全图基线），不参与定位。

### 2.3 为什么是离线采集 + 回放

手机不是 ROS 设备，且实时推流会引入 100~300 ms 的不可控延迟与时间戳抖动——
在 0.5 m/s 的手持移动下就是 5~15 cm 的系统性滞后，且**无法通过调参消除**。

离线采集把这部分误差从"不可控"变成"零"：视频转 bag 时按固定帧率重新生成时间戳，
每一帧的 `stamp` 严格对应曝光时刻。代价是系统不再实时，但任务书要求的验收方式
本身就是"一键启动回放"，两者一致。

### 2.4 为什么拟合外轮廓却必须用外径

管径 22.5 mm，外径 0.495 m、内径 0.450 m，相差 10%。若拟合外轮廓却用内径做尺度，
距离会系统性高估 10%，**而且任何残差判据都看不出来**——这是本项目最容易踩、也最难
自查的一个坑。详见 `docs/measurement.md`。

## 3. 系统架构

```
手机 mp4
   │  scripts/video_to_bag.py        （离线一次）
   ▼
rosbag2: /image_raw/compressed + /camera_info
   │  ros2 bag play --clock          （一键回放）
   ▼
detector_node
   ├── onnx_detector.py   YOLOv8 448x448 -> 候选框
   ├── pipeline.py        框内 Canny -> 椭圆拟合 -> 长轴解析解 -> PnP 精修
   ├── geometry.py        纯几何（无 ROS 依赖，可单测）
   ├── status.py          三态判定（纯函数，可单测）
   └── tf2                camera_optical_frame -> base_link
   ▼
/perception/basket_target (BasketTarget)
   ├── header.stamp        产生该估计的图像曝光时刻，不是发布时刻
   ├── header.frame_id     base_link
   ├── position            篮圈中心三维坐标（米）；无效时为 NaN
   └── status              MEASURED / INVALID / PREDICTED
```

消息定义见 `src/basket_perception_msgs/msg/BasketTarget.msg`。

### 3.1 base_link 是什么

**原点取手机机身几何中心，轴向取机身轴向（x 前 / y 左 / z 上）。**
"载体"就是手持的手机，因此把载体坐标系定在机身中心，与"人拿着手机移动"这个物理事实一致。

`base_link → camera_link` 的平移与旋转默认全为 0，即认为光心与机身中心重合；
`camera_link → camera_optical_frame` 是固定的光学系旋转（roll −90°、yaw −90°），由 REP-103/105 规定。

忽略光心偏移会让结果整体平移约 1 cm。该误差**小于内参未标定带来的 ±6%**，
因此当前取 0 并在 `docs/frames.md` 第 5 节明确记录了这一取舍及其量级。
换成相机支架后，改填 `cam_x/y/z` 即可，代码不动。

## 4. 快速开始

```bash
# 0. 依赖（Ubuntu 24.04 + ROS 2 Jazzy）
sudo apt install ros-jazzy-ros-base ros-jazzy-cv-bridge ros-jazzy-tf2-ros \
                 ros-jazzy-vision-msgs python3-colcon-common-extensions
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple onnxruntime numpy opencv-python pyyaml

# 1. 编译
./scripts/build.sh

# 2. 视频转 bag（内参用仓库附带的那份）
python3 src/basket_perception/scripts/video_to_bag.py \
    --video ~/Videos/test_video.mp4 \
    --camera-info config/camera_phone_1280x720.yaml --out ~/bags/n1

# 4. 一键回放
source install/setup.bash
ros2 launch basket_perception replay.launch.py \
    bag_path:=$HOME/bags/n1 \
    model_path:=$PWD/models/basket_yolov8_448.onnx
```

`replay.launch.py` 会同时拉起 `ros2 bag play --clock`、检测节点、两级静态 TF 与 RViz。
`use_sim_time` 已强制为 true——否则 TF 查询会抛 extrapolation，表现为"回放里全部 INVALID"。

> **内参是唯一还没定死的量。** 仓库里没有硬编码任何焦距，`eval_offline.py` 与
> `video_to_bag.py` 都必须显式给出 `--fx` 或 `--camera-info`。这是刻意的：
> 编造一个"看起来合理"的焦距，会让所有距离都错且无从发现。

## 5. 相机内参

**仓库已附带 `config/camera_phone_1280x720.yaml`**（fx = fy = 881 px，1280×720，
由棋盘格照片标定并折算到视频分辨率），开箱即用，不需要先标定。

需要重新标定时有两条路径：

| 路径 | 做法 | 耗时 | 适用 |
|---|---|---|---|
| A. 棋盘格 | 打印 `docs/checkerboard_A4.svg`，或用显示器显示 `docs/checkerboard_8x6_120px.png`，拍 20 张 | 40 min | 精度最好，可一并标畸变 |
| B. 单点尺度 | 卷尺量一次到篮圈中心的距离，`calibrate_scale.py` 反解 fx | 3 min | 手头只有一段视频 |

```bash
# 路径 A（屏幕显示，无需打印机；细节见 docs/CALIB_MONITOR.md）
python3 src/basket_perception/scripts/calibrate_from_images.py \
    --images ~/calib_photos --pattern 8x6 --square 33.20 \
    --video-size 1280x720 --out ~/calib/mono.yaml

# 路径 B
python3 src/basket_perception/scripts/calibrate_scale.py \
    --video ~/Videos/test_video.mp4 --frame 600 --distance 2.000 \
    --model models/basket_yolov8_448.onnx --out ~/calib/mono.yaml
```

两条路径的产物格式相同，下游脚本不区分来源，`calibration_method` 字段会记录用的是哪一种。
**注意**：手机拍照常为 4:3、录像为 16:9，内参必须按"全宽 + 垂直居中裁剪"折算到视频分辨率，
否则 fx 会差 30% 以上；`--video-size` 就是做这一步的。

## 6. 有效性判据

判定是**短路**的：按"越根本越先查"的顺序，返回第一条未通过的判据。
不用加权平均——平均会让一个致命缺陷被其他好指标稀释掉。

| 判据 | 触发 INVALID 的条件 | 物理原因 |
|---|---|---|
| `tf_unavailable` | 查不到 `base_link ← camera` 的变换 | 位置无法在目标坐标系下表达 |
| `no_candidate` | 无检测框，或框内无满足形状约束的椭圆 | 目标不在视野内或轮廓不闭合 |
| `truncated_at_border` | 椭圆外接矩形距画面边界 ≤ 2 px | **目标部分出画，可见弧段不足一圈，拟合中心朝画面内侧偏移** |
| `range_out_of_spec` | 距离不在 [0.8, 8.0] m | 超出单目尺度法的可用区间 |
| `aspect_degenerate` | 长短轴比 > 12（倾角 > 85°） | 可见弧段接近直线，长轴长度本身开始失真 |
| `area_out_of_band` | 椭圆面积占比不在 [0.0006, 0.45] | 太小则拟合被噪声主导；太大则即将贴脸出画 |
| `residual_high` | 投影椭圆与观测椭圆参数残差 > 4 px | 椭圆拟合被其他边缘污染，几何不自洽 |
| `temporal_jump` | 相邻有效帧等效速度 > 6 m/s | 物理上不可能，说明选错了候选或拟合跳变 |

`truncated_at_border` 是本项目独有的一条，也是最容易被忽略的一条：
目标出画时，长短轴比、面积占比、残差**都可能完全正常**，只有拟合中心已经偏了。
没有这条判据，系统会在最该报错的时刻输出一个看起来很合理的错值。

### 6.1 PREDICTED 的边界

`PREDICTED` 不是运动模型外推，而是**有界零阶保持**：无有效观测时，沿用最近 5 帧的中值，
最多保持 5 帧（30 fps 下 167 ms），超过即回到 `INVALID` 并清空缓冲。

引入它的依据是实测：600 帧内状态翻转为 67 次，其中绝大多数只断 1~5 帧。
逐帧翻 INVALID 并不代表目标消失，只代表某一帧椭圆拟合失败——这种"闪断"暴露给下游，
会让任何使用者误以为目标在反复出现与消失。

保持上限写死在参数里（`max_hold_frames`），并且**不做任何速度外推**：
篮圈在侧视时姿态不可观测（长短轴比 > 6 时椭圆接近直线），速度模型不可靠，
外推只会产生"看起来连续但已经错了"的轨迹。这一条与 `docs/design.md` D9 一致。

## 7. 实测结果

全部数字由 `scripts/eval_offline.py` 在 1203 帧测试视频上重算得出，可复现：

```bash
python3 src/basket_perception/scripts/eval_offline.py \
    --video ~/Videos/test_video.mp4 \
    --model models/basket_yolov8_448.onnx \
    --calib config/camera_phone_1280x720.yaml --out results/repro.csv
```

| 指标 | 全图几何基线 | 模型引导（本方案） |
|---|---|---|
| 实测帧 `MEASURED` | 21.4% | **90.1%** |
| 保持帧 `PREDICTED` | 32.9% | **0.9%** |
| 连续实测对 \|Δz\| 中位 | 68.2 mm | **7.7 mm** |
| 连续实测对 \|Δz\| 95 分位 | 1080.4 mm | **67.4 mm** |

**同一份数据、同一套几何代码，唯一差别是候选区域来自检测框还是全图。**

基线只对 20.8% 的帧给出真实观测，其余靠保持填补——"可用率 54%" 是假象。
模型引导把实测占比提到 90.1%，连续实测对的距离抖动 95 分位从 1080 mm 降到 67 mm。
（抖动只统计"连续两帧都是实测"的对：保持帧位置不变会把相邻差压成 0，让大量保持的系统
显得异常平滑，指标会失真。）

模型侧：1203 帧中 1160 帧给出检测（96.4%），最高置信度中位 0.800（P10 0.719 / P90 0.830）。

### 7.1 时间中值的作用

同一组数据、关闭中值滤波（`--window 1`）的对照：

| 指标 | 无平滑 | 中值窗口 5 |
|---|---|---|
| 连续实测对 \|Δz\| 中位 | 32.6 mm | **7.7 mm** |
| 连续实测对 \|Δz\| 95 分位 | 134.4 mm | **67.4 mm** |
| 实测帧占比 | 90.1% | 90.1% |

抖动降低约 **4 倍**，且抖动不再依赖保持帧填充。中值的作用不是"把曲线抹平"，而是压制椭圆拟合在篮圈
**外缘与内缘之间跳动**——管径 22.5 mm 对应 9% 的轴长差，而侧视时短轴只有 20~35 px，
两条边缘在 Canny 里强度相近。

完整阈值标定曲线、失败案例与调参取舍见 `docs/results.md`。

### 7.2 演示片（三维位置 + 结果状态）

```bash
python3 src/basket_perception/scripts/make_demo_video.py \
    --video ~/Videos/VID_20261204_175837.mp4 \
    --model models/basket_yolov8_448.onnx \
    --calib config/camera_phone_1280x720.yaml \
    --out results/demo.mp4 --csv results/demo.csv
```

画面左上按 `base_link` 口径（x 前 / y 左 / z 上）显示三维位置与三态，检测框与十字同色；
底部在失效原因首次出现时弹出说明。判据阈值直接读 `params_phone.yaml`，与节点同一份，
不会出现"演示一套、指标另一套"。

同一段 2132 帧（仰视 + 侧视 + 贴近）的统计：`MEASURED` **94.9%**、`PREDICTED` 0.9%、
`INVALID` 4.1%（距离越界 75 帧、贴边截断 13 帧）。

> **关于绝对精度**：三点卷尺核验（帧 120 / 430 / 600，真值 1.940 / 2.170 / 2.930 m）
> 显示相对误差为 −1.7%、−1.7%、−1.7%，成分为尺度因子的**系统性偏差**（fx 偏低约 1.7%），
> 与随机抖动无关；按 k = 1.017 修正后三点残差 ≤ 1.3 mm。
> 仓库默认输出不做该修正，以保持"标定内参下的直接解算"可追溯。详见 `docs/results.md` 第 6 节。

## 8. 目录结构

```
basket-perception-ros2/
├── models/
│   └── basket_yolov8_448.onnx      单类别（篮筐）检测模型
├── src/
│   ├── basket_perception_msgs/     BasketTarget.msg
│   └── basket_perception/
│       ├── basket_perception/
│       │   ├── detector_node.py    ROS 节点：订阅/发布/TF/可视化
│       │   ├── pipeline.py         检测->拟合->解算（无 ROS 依赖）
│       │   ├── geometry.py         纯几何：椭圆、解析解、PnP
│       │   ├── status.py           三态判定（纯函数）
│       │   └── onnx_detector.py    YOLOv8 推理与解码
│       ├── config/                 params_phone / params_uvc / params_rgbd
│       ├── launch/                 replay / live
│       ├── scripts/                标定、格式转换、评估、扫参、棋盘格
│       └── test/                   单元测试
├── scripts/                        仓库级一键脚本
├── docs/                           RUNBOOK / measurement / results / design
└── data/                           本地数据（gitignore）
```

## 9. 已知局限

1. **尺度依赖单点实测。** 外径量错 1 mm，4 m 处距离错约 8 mm，且无法用算法补偿。
2. **侧视时姿态不可观测。** 长短轴比 > 6 时椭圆接近直线，只能可靠给出中心位置，
   给不出圆平面的法向。因此 `PREDICTED` 只做零阶保持，不做速度外推——姿态不可靠时，
   速度模型也没有意义。
3. **卷帘快门未建模。** 手机是卷帘快门，快速横移时圆环会被拉成斜椭圆。
   本系统把它交给 `residual_high` 与 `truncated_at_border` 拦截，而不是建模补偿。
4. **单帧两义性只能靠先验消解。** 一个"略斜且略远"的圆与一个"更正且略近"的圆可以
   投影成同一个椭圆，这是单目观测圆目标的固有性质。系统用长轴解析解做初值、
   用上一帧解做帧间约束，但没有信息论层面的解法。
5. **模型只在自制数据集上训练。** 换场地、换光照、换篮筐后需要重训或微调。

## 10. 文档索引

| 文档 | 内容 |
|---|---|
| `docs/report.md` | 按任务书四节结构整理的实现报告（方案与实测 / 复现与输出 / 困难工况 / 选做） |
| `docs/RUNBOOK.md` | 从拿到视频到提交的完整操作流程，每步带验收标准 |
| `docs/measurement.md` | 实物测量清单与实测记录 |
| `docs/frames.md` | 坐标系定义与 `base_link` 的物理含义 |
| `docs/CALIB_MONITOR.md` | 用显示器做内参标定的完整流程（含摩尔纹与缩放排查） |
| `docs/results.md` | 阈值标定、对照实验、失败案例的真实数字 |
| `docs/design.md` | 关键设计决策与其被否决的备选方案 |

## 11. 许可

代码以 MIT 许可发布，见 `LICENSE`。`models/` 下的模型权重由本项目自行标注训练，
同样以 MIT 发布；若引用请注明来源。
