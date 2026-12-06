"""一键回放：验收红线第 1 条的可执行载体。

用法：
  ros2 launch basket_perception replay.launch.py bag_path:=/abs/path/to/session

设计要点：
  1) bag play 必须带 --clock，所有节点必须 use_sim_time=True。
     否则消息时间戳来自 bag（过去某个时刻），而节点用当前墙钟，
     TF 插值时直接抛 extrapolation into the future，表现为"回放里全部 INVALID"。
  2) 用 ExecuteProcess 调 `ros2 bag play` 而不是 Node(rosbag2_transport/player)：
     后者的可执行文件名在 Humble 与 Jazzy 之间发生过变化（player / play），
     命令行入口则在所有发行版保持一致，属于用稳定性换一点优雅的正确取舍。
  3) 提供 publish_static_tf 开关：若录包时漏了 /tf_static，可在此用实测外参补发，
     保证"同一份 bag 在任何机器上都能跑起来"这一可复现性要求。
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def _launch_setup(context, *args, **kwargs):
    bag_path = LaunchConfiguration("bag_path").perform(context)
    if not bag_path:
        raise RuntimeError(
            "必须指定 bag_path，例如 "
            "bag_path:=/home/user/bags/session_01"
        )

    rate = LaunchConfiguration("rate").perform(context)
    loop = LaunchConfiguration("loop").perform(context).lower() in ("true", "1", "yes")
    use_rviz = LaunchConfiguration("use_rviz").perform(context).lower() in ("true", "1", "yes")
    publish_static_tf = (
        LaunchConfiguration("publish_static_tf").perform(context).lower()
        in ("true", "1", "yes")
    )

    rviz_config = PathJoinSubstitution(
        [FindPackageShare("basket_perception"), "rviz", "basket.rviz"]
    )
    params_file = LaunchConfiguration("params_file")
    model_path = LaunchConfiguration("model_path").perform(context)

    # 模型路径由 launch 参数注入而不是写死在 YAML 里：
    # YAML 不支持 $(find-pkg-share) 之类的替换，写绝对路径会让仓库换台机器就跑不了，
    # 与"一键启动"的要求直接冲突。
    node_params = [params_file, {"use_sim_time": True}]
    if model_path:
        node_params.append({"onnx_model": model_path, "use_onnx": True})

    bag_cmd = ["ros2", "bag", "play", bag_path, "--clock", "-r", rate]
    if loop:
        bag_cmd.append("--loop")

    actions = [
        ExecuteProcess(cmd=bag_cmd, output="screen"),
        Node(
            package="basket_perception",
            executable="detector_node",
            name="basket_detector",
            output="screen",
            parameters=node_params,
        ),
    ]

    if publish_static_tf:
        # 两级变换，不能合并成一级。
        # 第一级 base_link -> camera_link 表达【机械安装】：板中心到光心的平移，
        # 以及相机外壳相对板面的俯仰/偏航。这些是卷尺和水平仪测得到的量。
        # 第二级 camera_link -> camera_optical_frame 是 ROS 的固定坐标约定
        # （x 前/y 左/z 上  ->  z 前/x 右/y 下），由 REP-105 规定，永远不变。
        # 若把两级压成一级，就等于要求用户直接填光学系的 roll，而光学系的 roll
        # 在物理上没有直观含义，必然填错，且错误表现为"位置整体偏转"，极难定位。
        actions.append(
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="camera_mount_tf",
                arguments=[
                    "--x", LaunchConfiguration("cam_x").perform(context),
                    "--y", LaunchConfiguration("cam_y").perform(context),
                    "--z", LaunchConfiguration("cam_z").perform(context),
                    "--roll", LaunchConfiguration("cam_roll").perform(context),
                    "--pitch", LaunchConfiguration("cam_pitch").perform(context),
                    "--yaw", LaunchConfiguration("cam_yaw").perform(context),
                    "--frame-id", "base_link",
                    "--child-frame-id", "camera_link",
                ],
                parameters=[{"use_sim_time": True}],
            )
        )
        actions.append(
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="camera_optical_tf",
                arguments=[
                    "--roll", "-1.5707963268",
                    "--pitch", "0",
                    "--yaw", "-1.5707963268",
                    "--frame-id", "camera_link",
                    "--child-frame-id", LaunchConfiguration("camera_frame").perform(context),
                ],
                parameters=[{"use_sim_time": True}],
            )
        )

    if use_rviz:
        actions.append(
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                arguments=["-d", rviz_config],
                parameters=[{"use_sim_time": True}],
            )
        )

    return actions


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "bag_path",
                default_value="",
                description="bag 目录的绝对路径（含 metadata.yaml 的那一层）",
            ),
            DeclareLaunchArgument("rate", default_value="1.0", description="回放倍速"),
            DeclareLaunchArgument("loop", default_value="false", description="是否循环播放"),
            DeclareLaunchArgument(
                "params_file",
                default_value=PathJoinSubstitution(
                    [FindPackageShare("basket_perception"), "config", "params_phone.yaml"]
                ),
                description="参数文件路径。默认手机离线方案；RGB-D 场景改用 config/params_rgbd.yaml",
            ),
            DeclareLaunchArgument(
                "model_path",
                default_value="",
                description="ONNX 模型绝对路径；给出即自动开启 use_onnx，留空则走全图几何基线",
            ),
            DeclareLaunchArgument("use_rviz", default_value="true", description="是否启动 RViz"),
            DeclareLaunchArgument(
                "publish_static_tf",
                default_value="true",
                description="用下列外参补发静态变换。手机方案必须为 true，"
                "因为手机录的视频本身不含 TF",
            ),
            DeclareLaunchArgument(
                "camera_frame",
                default_value="camera_optical_frame",
                description="相机光学系名。RGB-D 回放时通常为 camera_depth_optical_frame",
            ),
            DeclareLaunchArgument("cam_x", default_value="0.0"),
            DeclareLaunchArgument("cam_y", default_value="0.0"),
            DeclareLaunchArgument("cam_z", default_value="0.0"),
            DeclareLaunchArgument("cam_roll", default_value="0.0"),
            DeclareLaunchArgument("cam_pitch", default_value="0.0"),
            DeclareLaunchArgument("cam_yaw", default_value="0.0"),
            OpaqueFunction(function=_launch_setup),
        ]
    )
