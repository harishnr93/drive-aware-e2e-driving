from setuptools import setup

package_name = "driveaware_autoware"
setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/rviz", ["rviz/demo.rviz"]),
        (
            "share/" + package_name + "/config",
            [
                "config/vehicle_info.param.yaml",
                "config/simulator.param.yaml",
                "config/controller.param.yaml",
            ],
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="drive-aware failure monitor on Autoware interfaces",
    license="MIT",
    entry_points={
        "console_scripts": [
            "monitor_node = driveaware_autoware.monitor_node:main",
            "mini_controller_node = driveaware_autoware.mini_controller_node:main",
            "mini_vehicle_node = driveaware_autoware.mini_vehicle_node:main",
        ]
    },
)
