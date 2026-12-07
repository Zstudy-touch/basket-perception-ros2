# 全流程操作手册

从"手上只有一段手机视频"到"仓库可以提交"的完整流程。
每个阶段都有**验收标准**；不达标不要进入下一阶段，否则问题会连锁。

预计总耗时 **4~5 小时**，其中只有第 2 阶段必须在现场完成。

## 阶段总览

| 阶段 | 内容 | 耗时 | 是否需现场 |
|---|---|---|---|
| 0 | 环境与编译 | 30 min | 否 |
| 1 | 视频体检与抽帧检查 | 15 min | 否 |
| 2 | 现场测量（外径、距离真值） | 40 min | **是** |
| 3 | 内参标定 | 40 min | 否 |
| 4 | 视频转 bag | 15 min | 否 |
| 5 | 首次回放跑通 | 30 min | 否 |
| 6 | 阈值标定与参数固化 | 40 min | 否 |
| 7 | 精度评估 | 40 min | 否 |
| 8 | 困难工况对照实验 | 60 min | **是**（补拍） |
| 9 | 文档与录屏 | 60 min | 否 |

---

## 0 · 环境与编译

```bash
sudo apt install ros-jazzy-ros-base ros-jazzy-cv-bridge ros-jazzy-tf2-ros \
                 ros-jazzy-vision-msgs python3-colcon-common-extensions
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple onnxruntime numpy opencv-python pyyaml
```

ROS 2 Jazzy 对应 Ubuntu 24.04，Python 为 3.12。若你的发行版不同，改
`src/*/package.xml` 与 `CMakeLists.txt` 中的 `<depend>` 后重新编译即可，
代码本身不依赖特定发行版。

```bash
./scripts/build.sh
```

**验收标准**：`colcon build` 无 error；`source install/setup.bash && ros2 pkg list | grep basket`
能看到两个包。

---

## 1 · 视频体检

在动任何参数之前，先确认视频本身可分析。手机拍摄的常见问题是**可变帧率**——
若帧率不恒定，"按 1/fps 等间隔写时间戳"的假设不成立，运动速度会被错误还原。

```bash
python3 - <<'PY'
import cv2
p = "你的视频.mp4"
c = cv2.VideoCapture(p)
fps = c.get(cv2.CAP_PROP_FPS); n = c.get(cv2.CAP_PROP_FRAME_COUNT)
w = int(c.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"{w}x{h}  {fps:.3f} fps  {n} 帧  {n/fps:.1f} s")
PY
```

**验收标准**：分辨率与帧率是整数（1280×720 / 1920×1080 / 30 或 60），
`n/fps` 与播放器显示的时长一致（差 1 s 以内）。

再抽三帧看一眼篮圈在画面中的大小：

```bash
python3 src/basket_perception/scripts/eval_offline.py \
    --video 你的视频.mp4 --model models/basket_yolov8_448.onnx --calib config/camera_phone_1280x720.yaml --limit 1 \
    --dump-video results/check.mp4
```

**验收标准**：`results/check.mp4` 里椭圆能贴合篮圈外缘。若框到的是网或背板，
不要继续——先解决检测问题。

---

## 2 · 现场测量（唯一必须到现场的阶段）

按 `docs/measurement.md` 执行。两项必测：

1. **篮圈外径**：过圆心量三个方向取平均。**这是尺度基准，量错 1 mm，4 m 处错 8 mm。**
2. **距离真值**：在约 1.9 / 2.2 / 2.9 m 各标一个位置（对应测试视频第 120 / 430 / 600 帧
   的站位），量光心到篮圈中心的直线距离。

**验收标准**：三个方向的外径读数极差 ≤ 4 mm；三个距离真值记录到毫米。

拍照留存：卷尺读数、位置标记、相机安装方式。存 `docs/figures/`。

---

## 3 · 内参

**仓库已附带 `config/camera_phone_1280x720.yaml`**（fx=881，1280×720）。
只想跑通链路时直接用这个，跳过本阶段。

需要更高精度时再按下面任一方式重做。

### 路径 A：棋盘格（首选）

```bash
# 生成棋盘格（物理单位毫米，打印时选"实际大小"，不要"适应页面"）
python3 src/basket_perception/scripts/make_checkerboard.py --out docs/checkerboard_A4.svg

# 打印后用卡尺量两个相邻内角点，必须是 25.0 mm；不是就改 --square
# 拍 20 张：九个位置 × 三个倾角，覆盖画面四角与中心
python3 src/basket_perception/scripts/calibrate_from_images.py \
    --images ~/calib_photos --pattern 8x6 --square 25 --out ~/calib/chessboard.yaml
```

### 路径 B：屏幕棋盘格（无打印机时）

仓库已附带 `docs/checkerboard_8x6_120px.png`（1080×840，每格 120 px）。
显示时按 1:1、量出整幅宽度 ÷ 9 得到方格边长，再按路径 A 的命令跑标定。
详细步骤与摩尔纹排查见 `docs/CALIB_MONITOR.md`。

### 路径 C：单点尺度（只想快速跑通）

站到第 2 阶段量过的某个距离上，拍一张清晰的篮圈：

```bash
python3 src/basket_perception/scripts/calibrate_scale.py \
    --video 你的视频.mp4 --frame 600 --distance 2.000 \
    --model models/basket_yolov8_448.onnx \
    --verify 100:3.000,900:4.000 \
    --out ~/calib/phone_scale.yaml
```

**验收标准**：
- 路径 A：`RMS < 0.5 px`
- 路径 B：`--verify` 输出的三个距离误差**同号且量级相近**（说明是 fx 有偏，可线性修正）；
  若误差随距离单调增大，说明直径量错了，回第 2 阶段

---

## 4 · 视频转 bag

```bash
python3 src/basket_perception/scripts/video_to_bag.py \
    --video 你的视频.mp4 \
    --camera-info ~/calib/chessboard.yaml \
    --out ~/bags/n1 --quality 90
```

转换后的 bag 结构：`/image_raw/compressed` + `/camera_info`，
两路时间戳**逐帧完全相同**。

**验收标准**：

```bash
ros2 bag info ~/bags/n1
# 期望：messages 数是帧数的 2 倍；duration 与视频时长一致；无 loss
```

> 若 messages 只有帧数的 1 倍，说明 `camera_info` 没写进去。此时
> `ApproximateTimeSynchronizer` 永远等不到匹配消息，节点虽然订阅了但回调
> **永远不会触发，且终端不报任何错误**——这是最容易被误判为"算法跑不动"的坑。

---

## 5 · 首次回放跑通

```bash
source install/setup.bash
ros2 launch basket_perception replay.launch.py \
    bag_path:=$HOME/bags/n1 \
    model_path:=$PWD/models/basket_yolov8_448.onnx
```

**验收标准**（四条全过才算跑通）：

1. RViz 里能看到篮圈上的坐标轴，随画面移动而移动
2. 终端日志出现 `MEASURED`，且 `frame_id = base_link`
3. `ros2 topic echo /perception/basket_target --field header.stamp` 的秒数在 0~40 之间
   （bag 时间轴从 0 起算，**不是当前时间**，属正常）
4. 篮圈移出画面时，状态翻成 `INVALID`，`reason` 明确指向原因

若全部输出 `INVALID` 且原因是 `tf_unavailable`：检查 `publish_static_tf:=true`
是否生效，以及 `use_sim_time` 是否为 true。

---

## 6 · 阈值标定

先确认默认阈值在你的数据上的表现，再决定是否调整：

```bash
python3 src/basket_perception/scripts/eval_offline.py \
    --video 你的视频.mp4 --model models/basket_yolov8_448.onnx \
    --calib ~/calib/chessboard.yaml --out results/tune.csv
```

关注三行输出：有效帧占比、`INVALID` 原因分布、相邻帧 `|Δz|`。

| 症状 | 调整 |
|---|---|
| `aspect_degenerate` 占多数 | 你的场景比默认更侧视，提高 `max_aspect`；但先确认不是拟合到了别的东西 |
| `truncated_at_border` 占多数 | 正常，说明目标经常出画；这是正确的拦截 |
| `residual_high` 占多数 | 椭圆拟合被其他边缘污染，降低 `prefilter_max_aspect` 或收紧 `bbox_axis_tolerance` |
| 抖动偏大但覆盖率足够 | 收紧 `bbox_axis_tolerance`（覆盖率换精度） |

标定完把值写回 `config/params_phone.yaml`，并在 `docs/results.md` 里记录扫参曲线。

**验收标准**：参数文件里的每个阈值都能说出"为什么是这个数"，而不是抄默认值。

---

## 7 · 精度评估

```bash
python3 src/basket_perception/scripts/eval_offline.py \
    --video 你的视频.mp4 --model models/basket_yolov8_448.onnx \
    --calib ~/calib/chessboard.yaml --out results/accuracy.csv
```

把第 2 阶段的距离真值填进 `docs/results.md` 第 6 节，算出绝对误差与修正系数。

**验收标准**：三个站位的误差都被记录且方向一致；误差随距离的变化趋势有解释
（通常是随距离平方增长，因为像素量化误差被放大）。

---

## 8 · 困难工况对照实验

任务书要求"自选一个会影响结果的困难工况"并证明其影响。**一段正常视频不够。**

| 编号 | 工况 | 怎么拍 | 预期被哪条判据拦住 |
|---|---|---|---|
| N1 | 正常正面 | 站 2 m 缓慢平移 | 全部 MEASURED |
| N2 | 正常斜侧 | 站 3 m 绕行 | 全部 MEASURED |
| H1 | 快速旋转 | 原地快速转身，让篮圈扫过画面 | `temporal_jump` / `residual_high` |
| H2 | 部分出画 | 贴着画面边缘取景，让篮圈一半在画外 | `truncated_at_border` |

每段 30~60 s，锁 30 fps，关电子防抖。

```bash
for seg in n1 n2 h1 h2; do
  python3 src/basket_perception/scripts/video_to_bag.py \
      --video ~/Videos/$seg.mp4 --camera-info ~/calib/chessboard.yaml --out ~/bags/$seg
done

for seg in n1 n2 h1 h2; do
  echo "=== $seg ==="
  python3 src/basket_perception/scripts/eval_offline.py \
      --video ~/Videos/$seg.mp4 --model models/basket_yolov8_448.onnx \
      --calib ~/calib/chessboard.yaml
done
```

**验收标准**：H 段的 `INVALID` 比例显著高于 N 段，且原因分布符合上表预测。
如果 H1 的 `INVALID` 比例没有上升，说明你的困难工况选得不够难，或者判据太松。

---

## 9 · 文档与录屏

### 需要更新的文档

- `docs/results.md`：按你的数据更新对照表
- `docs/measurement.md`：填入实测值与照片
- `README.md` 第 7 节：替换为你自己数据算出的对照表

### 录屏脚本（1~2 分钟，一次录完）

| 时间 | 画面 | 旁白要点 |
|---|---|---|
| 0:00–0:15 | 实物篮圈 + 卷尺读数 | "外径 0.495 m，这是系统唯一的尺度来源" |
| 0:15–0:40 | N1 回放，RViz 坐标轴跟着动 | "输出在 base_link 下，带 stamp 与 frame_id" |
| 0:40–1:00 | H2 回放，篮圈越过边界 | "状态翻成 INVALID，原因是 truncated_at_border" |
| 1:00–1:20 | H1 回放，剧烈抖动 | "快速旋转时判为不可信，系统宁愿不给数" |
| 1:20–1:30 | 终端 `ros2 bag info` + 一条命令回放 | "任何人拿到这个 bag 都能复现" |

**验收标准**：评委能只看录屏就明白"系统什么时候给数、什么时候不给、为什么"。

---

## 提交前自检

```bash
# 单元测试
PYTHONPATH=src/basket_perception python3 -m pytest src/basket_perception/test/ -q

# 语法
python3 -m py_compile src/basket_perception/basket_perception/*.py \
                      src/basket_perception/launch/*.py \
                      src/basket_perception/scripts/*.py

# 确认没有把本地绝对路径、bag、视频提交进仓库
git status --short
git ls-files | grep -E "\.(bag|db3|mp4)$" && echo "错误：数据文件被纳入了版本控制"
```

任务书的两条红线对应到本仓库：

1. **可复现** → `replay.launch.py` 一条命令；bag 不含在本仓库，但 `video_to_bag.py`
   能从同一段视频生成逐帧一致的 bag
2. **有效与无效分清** → `status.py` 的八条判据 + `results.md` 的原因分布统计

---

## 附 · 生成演示片（1~2 分钟）

```bash
PYTHONPATH=src/basket_perception python3 src/basket_perception/scripts/make_demo_video.py \
    --video <原视频> --model models/basket_yolov8_448.onnx \
    --calib config/camera_phone_1280x720.yaml \
    --out results/demo.mp4 --csv results/demo.csv
```

**验收标准**：片长 70~90 s；左上角三态与三维位置随画面变化；失效时段能看到原因字幕；
片尾统计与 `demo.csv` 一致。
