"""实时运行：接真实相机。

与 replay.launch.py 的差别只有两处：数据源换成相机驱动、use_sim_time 为 False。
其余参数、节点、RViz 配置完全共用——这正是"回放能代表实时"的前提：
两个入口跑的是同一份代码、同一套参数。

相机驱动不在这里硬编码包名，因为 Astra Pro 在 ROS 2 上有三条可行路径
（详见 README 的"驱动选型"一节），用 camera_launch 参数注入即可切换。
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def _launch_setup(context, *args, **kwargs):
    actions = []

    camera_launch = LaunchConfiguration("camera_launch").perform(context).strip()
    if camera_launch:
        # 允许直接给一个 .launch.py / .launch.xml 的绝对路径
        actions.append(
            IncludeLaunchDescription(AnyLaunchDescriptionSource(camera_launch))
        )

    params_file = LaunchConfiguration("params_file")
    model_path = LaunchConfiguration("model_path").perform(context)
    node_params = [params_file, {"use_sim_time": False}]
    if model_path:
        node_params.append({"onnx_model": model_path, "use_onnx": True})
    rviz_config = PathJoinSubstitution(
        [FindPackageShare("basket_perception"), "rviz", "basket.rviz"]
    )

    actions.append(
        Node(
            package="basket_perception",
            executable="detector_node",
            name="basket_detector",
            output="screen",
            parameters=node_params,
        )
    )

    # 单目 UVC 相机不会自己发布 TF，必须在这里补。
    # 两级结构的原因见 replay.launch.py 中的同名注释：机械安装角与光学系
    # 坐标约定必须分开表达，否则用户会被要求填写物理上无意义的量。
    if LaunchConfiguration("publish_static_tf").perform(context).lower() in (
        "true",
        "1",
        "yes",
    ):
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
            )
        )

    if LaunchConfiguration("use_rviz").perform(context).lower() in ("true", "1", "yes"):
        actions.append(
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                arguments=["-d", rviz_config],
            )
        )

    return actions


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "camera_launch",
                default_value="",
                description="相机驱动 launch 文件的绝对路径；留空表示驱动已单独启动",
            ),
            DeclareLaunchArgument(
                "params_file",
                default_value=PathJoinSubstitution(
                    [FindPackageShare("basket_perception"), "config", "params_uvc.yaml"]
                ),
                description="参数文件路径。实时 UVC 摄像头默认 params_uvc.yaml；手机离线方案请指定 params_phone.yaml",
            ),
            DeclareLaunchArgument(
                "publish_static_tf",
                default_value="true",
                description="是否由本 launch 发布 base_link -> camera_link -> optical 的静态变换",
            ),
            DeclareLaunchArgument("camera_frame", default_value="camera_optical_frame"),
            DeclareLaunchArgument("cam_x", default_value="0.0"),
            DeclareLaunchArgument("cam_y", default_value="0.0"),
            DeclareLaunchArgument("cam_z", default_value="0.0"),
            DeclareLaunchArgument("cam_roll", default_value="0.0"),
            DeclareLaunchArgument("cam_pitch", default_value="0.0"),
            DeclareLaunchArgument("cam_yaw", default_value="0.0"),
            DeclareLaunchArgument("use_rviz", default_value="true"),
            DeclareLaunchArgument(
                "model_path",
                default_value="",
                description="ONNX 模型绝对路径；给出即自动开启 use_onnx",
            ),
            OpaqueFunction(function=_launch_setup),
        ]
    )
