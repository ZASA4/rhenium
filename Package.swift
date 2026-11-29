// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "RHENIUM",
    platforms: [
        .macOS(.v14),
        .iOS(.v17)
    ],
    products: [
        .library(name: "RhenCABI", targets: ["RhenCABI"]),
        .library(name: "SharedCore", targets: ["SharedCore"]),
        .library(name: "RhenOpticalCompositor", targets: ["RhenOpticalCompositor"]),
        .library(name: "RheniumWidgets", targets: ["RheniumWidgets"]),
        .library(name: "RheniumEdgePro", targets: ["RheniumEdgePro"]),
        .library(name: "RheniumPocket", targets: ["RheniumPocket"]),
        .executable(name: "RheniumStudio", targets: ["RheniumStudio"])
    ],
    targets: [
        .target(
            name: "RhenCABI",
            path: "rhen_core",
            publicHeadersPath: "include"
        ),
        .target(
            name: "SharedCore",
            dependencies: ["RhenCABI"],
            path: "apps/SharedCore"
        ),
        .target(
            name: "RhenOpticalCompositor",
            dependencies: ["RhenCABI", "SharedCore"],
            path: "apps/RhenOpticalCompositor",
            resources: [
                .copy("Shaders")
            ]
        ),
        .target(
            name: "RheniumWidgets",
            dependencies: ["SharedCore", "RhenOpticalCompositor"],
            path: "apps/Widgets"
        ),
        .target(
            name: "RheniumEdgePro",
            dependencies: ["SharedCore", "RhenOpticalCompositor"],
            path: "apps/iPadEdgePro"
        ),
        .target(
            name: "RheniumPocket",
            dependencies: ["SharedCore", "RhenOpticalCompositor"],
            path: "apps/iPhonePocket"
        ),
        .executableTarget(
            name: "RheniumStudio",
            dependencies: [
                "RhenCABI",
                "SharedCore",
                "RhenOpticalCompositor",
                "RheniumWidgets",
                "RheniumEdgePro",
                "RheniumPocket"
            ],
            path: "apps/MacStudio"
        ),
        .testTarget(
            name: "Block1SpatialStudioTests",
            dependencies: [
                "RhenCABI",
                "SharedCore",
                "RhenOpticalCompositor",
                "RheniumWidgets",
                "RheniumEdgePro",
                "RheniumPocket",
                "RheniumStudio"
            ],
            path: "tests/Block1SpatialStudioTests"
        )
    ]
)
