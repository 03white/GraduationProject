"""
LAS 统计离群点滤波（SOR / Statistical Outlier Removal）

基于各点到 k 近邻平均距离的均值与标准差，剔除距离明显偏大的离群点；
实现使用 Open3D remove_statistical_outlier，与 laspy 读写衔接以保留
classification、RGB 等维度。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import laspy
import numpy as np

from main import load_las_to_open3d


def statistical_outlier_filter_las(
    input_path: Path,
    output_path: Path,
    nb_neighbors: int,
    std_ratio: float,
) -> tuple[int, int]:
    """
    对 LAS 做统计离群滤波并写出新文件。

    :param nb_neighbors: 用于估计局部密度的近邻个数 k
    :param std_ratio: 阈值倍数；点到邻域均距超过 (全局均值 + std_ratio * 全局标准差) 则剔除
    :return: (原始点数, 滤波后点数)
    """
    if nb_neighbors < 2:
        raise ValueError("nb_neighbors 至少为 2（需要至少一个邻居参与统计）。")
    if std_ratio <= 0:
        raise ValueError("std_ratio 必须为正数。")

    las = laspy.read(input_path)
    n0 = len(las.x)
    if n0 == 0:
        raise ValueError("输入 LAS 为空。")
    if n0 < nb_neighbors:
        raise ValueError(
            f"点数 {n0} 小于 nb_neighbors={nb_neighbors}，无法做统计滤波。"
        )

    pcd = load_las_to_open3d(input_path)
    _, keep_indices = pcd.remove_statistical_outlier(
        nb_neighbors=nb_neighbors,
        std_ratio=std_ratio,
    )
    keep = np.asarray(keep_indices, dtype=np.int64)

    filtered = las[keep]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    filtered.write(output_path)
    return n0, len(filtered.x)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LAS 统计离群点滤波：基于 k 近邻距离分布剔除离群点（SOR）。"
    )
    parser.add_argument("--input", "-i", type=Path, required=True, help="输入 .las 路径")
    parser.add_argument("--output", "-o", type=Path, required=True, help="输出 .las 路径")
    parser.add_argument(
        "--nb-neighbors",
        "-k",
        type=int,
        default=20,
        help="近邻个数 k（Open3D nb_neighbors），默认 20",
    )
    parser.add_argument(
        "--std-ratio",
        "-s",
        type=float,
        default=2.0,
        help="标准差倍数阈值（Open3D std_ratio），越大保留越多，默认 2.0",
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"找不到输入文件: {args.input.resolve()}")

    before, after = statistical_outlier_filter_las(
        args.input,
        args.output,
        nb_neighbors=args.nb_neighbors,
        std_ratio=args.std_ratio,
    )
    removed = before - after
    print(f"输入点数: {before:,}")
    print(f"输出点数: {after:,}")
    print(f"剔除点数: {removed:,} ({100.0 * removed / before:.2f}%)")
    print(f"已写入: {args.output.resolve()}")


if __name__ == "__main__":
    main()
