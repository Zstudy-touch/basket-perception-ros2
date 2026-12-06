# 篮筐目标观测结果
#
# 设计要点：
# 1) 位置与时间戳必须同源。header.stamp 取的是【触发本次测量的那一帧图像】的时间，
#    而不是节点处理完成的时间。否则回放时位置与时间会错位，TF 插值还会报 extrapolation。
# 2) frame_id 恒为参数 target_frame（默认 base_link），绝不允许发布相机坐标系下的值，
#    否则下游拿到的是"相机眼里的坐标"，随相机姿态漂移，无法用于控制。
# 3) status 三态互斥。INVALID 时 position 字段仍然填写（填最后一次的预测或零值），
#    但消费者【必须】先判 status 再决定是否使用，这一点在 README 中明确约定。

std_msgs/Header header

# 篮筐几何中心在 header.frame_id 下的三维位置，单位：米
geometry_msgs/Point position

# ---- 状态枚举 ----
# INVALID  : 本次结果不可信，下游必须丢弃
# MEASURED : 本次结果来自有效观测，可直接使用
# PREDICTED: 本次结果来自短时预测（无观测时的外推），有保质期
uint8 INVALID=0
uint8 MEASURED=1
uint8 PREDICTED=2

uint8 status INVALID

# 综合置信度 0.0 ~ 1.0。由各判据余量加权得到，INVALID 时保留原始值便于调参分析
float32 confidence

# PnP 重投影均方根误差，单位：像素。INVALID 且无解时填 -1.0
float32 reproj_error_px

# 目标沿相机光轴的距离，单位：米。用于快速判断是否超出结构光量程
float32 range_m

# 人可读的状态说明。INVALID 时写失效原因（如 "ellipse_ratio 4.2 > 3.5"），
# 直接显示在 RViz 与终端，是录屏时最直观的证据
string reason
