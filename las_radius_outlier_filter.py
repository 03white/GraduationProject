"""
LAS 半径离群点滤波（噪声半径滤波）

在半径内邻居数量少于阈值的点视为孤立噪声并剔除；实现基于 Open3D
remove_radius_outlier，与 laspy 读写衔接以保留 classification、RGB 等维度。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import laspy
import numpy as np
import open3d as o3d

from main import load_las_to_open3d


def radius_filter_las(
    input_path: Path,
    output_path: Path,
    radius: float,
    min_neighbors: int,
) -> tuple[int, int]:
    """
    对 LAS 做半径滤波并写出新文件。

    :param radius: 搜索半径（与点云坐标同单位，一般为米）
    :param min_neighbors: 半径内至少需要多少个邻居才保留该点（不含自身时常写作 nb_points）
    :return: (原始点数, 滤波后点数)
    """
    if radius <= 0:
        raise ValueError("radius 必须为正数。")
    if min_neighbors < 1:
        raise ValueError("min_neighbors 至少为 1。")

    las = laspy.read(input_path)
    n0 = len(las.x)
    if n0 == 0:
        raise ValueError("输入 LAS 为空。")

    pcd = load_las_to_open3d(input_path)
    _, keep_indices = pcd.remove_radius_outlier(nb_points=min_neighbors, radius=radius)
    keep = np.asarray(keep_indices, dtype=np.int64)

    filtered = las[keep]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    filtered.write(output_path)
    return n0, len(filtered.x)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LAS 半径离群点滤波：剔除半径内邻居过少的孤立点。"
    )
    parser.add_argument("--input", "-i", type=Path, required=True, help="输入 .las 路径")
    parser.add_argument("--output", "-o", type=Path, required=True, help="输出 .las 路径")
    parser.add_argument(
        "--radius",
        "-r",
        type=float,
        default=0.5,
        help="搜索半径（米或与坐标一致），默认 0.5",
    )
    parser.add_argument(
        "--min-neighbors",
        "-n",
        type=int,
        default=16,
        help="半径内最少邻居数（Open3D nb_points），点数少则适当减小，默认 16",
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"找不到输入文件: {args.input.resolve()}")

    before, after = radius_filter_las(
        args.input,
        args.output,
        radius=args.radius,
        min_neighbors=args.min_neighbors,
    )
    removed = before - after
    print(f"输入点数: {before:,}")
    print(f"输出点数: {after:,}")
    print(f"剔除点数: {removed:,} ({100.0 * removed / before:.2f}%)")
    print(f"已写入: {args.output.resolve()}")


if __name__ == "__main__":
    main()
