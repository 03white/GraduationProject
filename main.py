import argparse
import csv
import copy
from pathlib import Path

import laspy
import numpy as np
import open3d as o3d


def load_las_to_open3d(las_path: Path) -> o3d.geometry.PointCloud:
    """读取 .las 并转为 Open3D 点云对象。"""
    las = laspy.read(las_path)
    points = np.vstack((las.x, las.y, las.z)).T.astype(np.float64)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    # 如果 LAS 里有 RGB，就同步带到点云中
    if all(hasattr(las, c) for c in ("red", "green", "blue")):
        colors = np.vstack((las.red, las.green, las.blue)).T.astype(np.float64)
        max_color = colors.max() if colors.size > 0 else 0.0
        if max_color > 0:
            colors = colors / max_color
            pcd.colors = o3d.utility.Vector3dVector(colors)

    return pcd


def segment_ground_ransac(
    pcd: o3d.geometry.PointCloud,
    distance_threshold: float,
    ransac_n: int,
    num_iterations: int,
) -> tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud, list[int]]:
    """用 RANSAC 拟合地面平面并分离地面/非地面点。"""
    _, inliers = pcd.segment_plane(
        distance_threshold=distance_threshold,
        ransac_n=ransac_n,
        num_iterations=num_iterations,
    )
    ground = pcd.select_by_index(inliers)
    non_ground = pcd.select_by_index(inliers, invert=True)
    return ground, non_ground, inliers


def segment_ground_csf(
    pcd: o3d.geometry.PointCloud,
    cloth_resolution: float,
    rigidness: int,
    class_threshold: float,
    iterations: int,
    b_sloop_smooth: bool,
) -> tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud, list[int]]:
    """用 CSF 算法分离地面/非地面点。"""
    try:
        import CSF
    except ImportError as exc:
        raise ImportError(
            "未安装 CSF Python 包。请先执行: pip install cloth-simulation-filter"
        ) from exc

    xyz = np.asarray(pcd.points, dtype=np.float64)
    if xyz.size == 0:
        return pcd, pcd, []

    csf = CSF.CSF()
    csf.params.cloth_resolution = cloth_resolution
    csf.params.rigidness = rigidness
    csf.params.class_threshold = class_threshold
    csf.params.interations = iterations
    csf.params.bSloopSmooth = b_sloop_smooth

    csf.setPointCloud(xyz)
    ground_idx = CSF.VecInt()
    non_ground_idx = CSF.VecInt()
    csf.do_filtering(ground_idx, non_ground_idx)

    ground_inliers = list(ground_idx)
    ground = pcd.select_by_index(ground_inliers)
    non_ground = pcd.select_by_index(ground_inliers, invert=True)
    return ground, non_ground, ground_inliers


def parse_ground_class_codes(codes_text: str) -> set[int]:
    """解析地面类别编码字符串，例如 '2,8' -> {2, 8}。"""
    parsed = set()
    for item in codes_text.split(","):
        item = item.strip()
        if item:
            parsed.add(int(item))
    if not parsed:
        raise ValueError("ground_class_codes 不能为空，请至少提供一个类别编码，例如 2")
    return parsed


def evaluate_ground_filter(
    total_points: int,
    predicted_ground_indices: list[int],
    gt_is_ground: np.ndarray,
) -> dict[str, float]:
    """计算一类误差、二类误差和总误差。"""
    pred_is_ground = np.zeros(total_points, dtype=bool)
    pred_is_ground[np.asarray(predicted_ground_indices, dtype=np.int64)] = True

    tp = int(np.sum(pred_is_ground & gt_is_ground))
    fn = int(np.sum((~pred_is_ground) & gt_is_ground))
    fp = int(np.sum(pred_is_ground & (~gt_is_ground)))
    tn = int(np.sum((~pred_is_ground) & (~gt_is_ground)))

    type1 = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    type2 = fp / (tn + fp) if (tn + fp) > 0 else 0.0
    total = (fp + fn) / total_points if total_points > 0 else 0.0

    return {
        "tp": float(tp),
        "fn": float(fn),
        "fp": float(fp),
        "tn": float(tn),
        "type1_error": type1,
        "type2_error": type2,
        "total_error": total,
    }


def refine_ground_by_normal_variation(
    pcd: o3d.geometry.PointCloud,
    ground_indices: list[int],
    radius: float,
    max_nn: int,
    variation_threshold: float,
    max_tilt_deg: float,
) -> tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud, list[int]]:
    """
    用邻域法线变化率和法线倾角对初始地面结果做精修。
    - 法线变化率高：通常为边缘/植被等复杂结构，剔除出地面
    - 法线倾角过大：通常不是稳定地面，剔除出地面
    """
    if not ground_indices:
        empty = pcd.select_by_index([])
        return empty, pcd, []

    ground_pcd = pcd.select_by_index(ground_indices)
    ground_pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn)
    )
    ground_pcd.orient_normals_to_align_with_direction(np.array([0.0, 0.0, 1.0]))

    normals = np.asarray(ground_pcd.normals)
    tree = o3d.geometry.KDTreeFlann(ground_pcd)
    cos_tilt_threshold = np.cos(np.deg2rad(max_tilt_deg))

    keep_local_indices = []
    for i in range(len(normals)):
        _, nn_idx, _ = tree.search_hybrid_vector_3d(ground_pcd.points[i], radius, max_nn)
        if len(nn_idx) <= 1:
            continue

        n_i = normals[i]
        neigh = normals[np.asarray(nn_idx, dtype=np.int64)]
        # 变化率: 1-|cos(theta)|，越大表示法线变化越剧烈
        variation = float(np.mean(1.0 - np.abs(neigh @ n_i)))
        tilt_ok = abs(float(n_i[2])) >= cos_tilt_threshold
        if variation <= variation_threshold and tilt_ok:
            keep_local_indices.append(i)

    refined_ground_indices = [ground_indices[i] for i in keep_local_indices]
    refined_ground = pcd.select_by_index(refined_ground_indices)
    refined_non_ground = pcd.select_by_index(refined_ground_indices, invert=True)
    return refined_ground, refined_non_ground, refined_ground_indices


def print_metrics(tag: str, metrics: dict[str, float]) -> None:
    print(f"------ 误差评估（{tag}）------")
    print(f"Type I Error（一类误差）: {metrics['type1_error']:.6f}")
    print(f"Type II Error（二类误差）: {metrics['type2_error']:.6f}")
    print(f"Total Error（总误差）: {metrics['total_error']:.6f}")
    print(
        f"TP={int(metrics['tp'])}, FN={int(metrics['fn'])}, "
        f"FP={int(metrics['fp'])}, TN={int(metrics['tn'])}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="加载 LAS 并进行地面/非地面分割（RANSAC 或 CSF）")
    parser.add_argument(
        "--las_path",
        type=str,
        default="",
        help="LAS 文件路径；不传时自动读取 data 目录下第一个 .las",
    )
    parser.add_argument(
        "--voxel_size",
        type=float,
        default=0.0,
        help="可选：体素降采样大小，0 表示不降采样",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="csf",
        choices=["ransac", "csf"],
        help="分割方法：ransac 或 csf（默认 csf）",
    )
    parser.add_argument(
        "--distance_threshold",
        type=float,
        default=0.2,
        help="RANSAC 地面阈值（点到平面距离，小于该值判为地面）",
    )
    parser.add_argument(
        "--ransac_n",
        type=int,
        default=3,
        help="RANSAC 每次采样点数",
    )
    parser.add_argument(
        "--num_iterations",
        type=int,
        default=2000,
        help="RANSAC 迭代次数",
    )
    parser.add_argument(
        "--no_vis",
        action="store_true",
        help="仅导出结果，不弹可视化窗口",
    )
    parser.add_argument(
        "--cloth_resolution",
        type=float,
        default=0.5,
        help="CSF 参数：布料分辨率（常用 0.2~1.0）",
    )
    parser.add_argument(
        "--rigidness",
        type=int,
        default=3,
        help="CSF 参数：刚度等级（1,2,3）",
    )
    parser.add_argument(
        "--class_threshold",
        type=float,
        default=0.5,
        help="CSF 参数：地面分类阈值",
    )
    parser.add_argument(
        "--csf_iterations",
        type=int,
        default=500,
        help="CSF 参数：迭代次数",
    )
    parser.add_argument(
        "--sloop_smooth",
        action="store_true",
        help="CSF 参数：是否启用坡地平滑（复杂坡地可开启）",
    )
    parser.add_argument(
        "--eval_with_las_class",
        action="store_true",
        help="使用 LAS classification 字段进行误差评估（需真值类别）",
    )
    parser.add_argument(
        "--ground_class_codes",
        type=str,
        default="2",
        help="真值中哪些 classification 视为地面，逗号分隔，默认 2",
    )
    parser.add_argument(
        "--normal_refine",
        action="store_true",
        help="启用法线微分近似（法线变化率）对地面结果精修",
    )
    parser.add_argument(
        "--normal_radius",
        type=float,
        default=1.0,
        help="法线估计与变化率计算邻域半径",
    )
    parser.add_argument(
        "--normal_max_nn",
        type=int,
        default=30,
        help="法线估计与变化率计算最大邻域点数",
    )
    parser.add_argument(
        "--normal_variation_threshold",
        type=float,
        default=0.08,
        help="法线变化率阈值，越小越严格",
    )
    parser.add_argument(
        "--max_ground_tilt_deg",
        type=float,
        default=45.0,
        help="允许作为地面的最大法线倾角（度）",
    )
    args = parser.parse_args()

    if args.las_path:
        las_path = Path(args.las_path)
    else:
        las_candidates = sorted(Path("data").glob("*.las"))
        if not las_candidates:
            raise FileNotFoundError("未找到 LAS 文件：请将 .las 放到 data/，或通过 --las_path 指定路径")
        las_path = las_candidates[0]

    if not las_path.exists():
        raise FileNotFoundError(f"找不到 LAS 文件: {las_path.resolve()}")

    las_data = laspy.read(las_path)
    pcd = load_las_to_open3d(las_path)
    print(f"已加载 LAS: {las_path.resolve()}")
    print(f"原始点数: {len(pcd.points)}")

    if args.voxel_size > 0:
        pcd = pcd.voxel_down_sample(voxel_size=args.voxel_size)
        print(f"降采样后点数: {len(pcd.points)} (voxel_size={args.voxel_size})")

    if args.method == "ransac":
        ground, non_ground, inliers = segment_ground_ransac(
            pcd=pcd,
            distance_threshold=args.distance_threshold,
            ransac_n=args.ransac_n,
            num_iterations=args.num_iterations,
        )
    else:
        ground, non_ground, inliers = segment_ground_csf(
            pcd=pcd,
            cloth_resolution=args.cloth_resolution,
            rigidness=args.rigidness,
            class_threshold=args.class_threshold,
            iterations=args.csf_iterations,
            b_sloop_smooth=args.sloop_smooth,
        )

    print(f"分割方法: {args.method}")
    print(f"地面点数: {len(inliers)}")
    print(f"非地面点数: {len(non_ground.points)}")
    initial_inliers = list(inliers)

    out_dir = Path("output")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = las_path.stem
    ground_path = out_dir / f"{stem}_ground.ply"
    non_ground_path = out_dir / f"{stem}_non_ground.ply"
    o3d.io.write_point_cloud(str(ground_path), ground)
    o3d.io.write_point_cloud(str(non_ground_path), non_ground)
    print(f"地面点已导出: {ground_path.resolve()}")
    print(f"非地面点已导出: {non_ground_path.resolve()}")

    if args.normal_refine:
        print("启用法线变化率精修中...")
        ground, non_ground, inliers = refine_ground_by_normal_variation(
            pcd=pcd,
            ground_indices=inliers,
            radius=args.normal_radius,
            max_nn=args.normal_max_nn,
            variation_threshold=args.normal_variation_threshold,
            max_tilt_deg=args.max_ground_tilt_deg,
        )
        refined_ground_path = out_dir / f"{stem}_ground_refined.ply"
        refined_non_ground_path = out_dir / f"{stem}_non_ground_refined.ply"
        o3d.io.write_point_cloud(str(refined_ground_path), ground)
        o3d.io.write_point_cloud(str(refined_non_ground_path), non_ground)
        print(f"精修后地面点数: {len(inliers)}")
        print(f"精修后非地面点数: {len(non_ground.points)}")
        print(f"精修地面点已导出: {refined_ground_path.resolve()}")
        print(f"精修非地面点已导出: {refined_non_ground_path.resolve()}")

    if args.eval_with_las_class:
        if args.voxel_size > 0:
            raise ValueError("开启评估时请将 --voxel_size 设为 0，避免下采样后索引与真值不一致")
        if not hasattr(las_data, "classification"):
            raise ValueError("当前 LAS 不包含 classification 字段，无法计算误差")

        ground_codes = parse_ground_class_codes(args.ground_class_codes)
        gt_class = np.asarray(las_data.classification)
        gt_is_ground = np.isin(gt_class, list(ground_codes))
        initial_metrics = evaluate_ground_filter(
            total_points=len(pcd.points),
            predicted_ground_indices=initial_inliers,
            gt_is_ground=gt_is_ground,
        )
        final_metrics = evaluate_ground_filter(
            total_points=len(pcd.points),
            predicted_ground_indices=inliers,
            gt_is_ground=gt_is_ground,
        )
        print(f"地面真值类别: {sorted(ground_codes)}")
        print_metrics("初始分割结果", initial_metrics)
        if args.normal_refine:
            print_metrics("法线变化率精修后", final_metrics)

        metrics_path = out_dir / f"{stem}_{args.method}_metrics.csv"
        with metrics_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "stage",
                    "method",
                    "ground_class_codes",
                    "tp",
                    "fn",
                    "fp",
                    "tn",
                    "type1_error",
                    "type2_error",
                    "total_error",
                ]
            )
            writer.writerow(
                [
                    "initial",
                    args.method,
                    ";".join(str(c) for c in sorted(ground_codes)),
                    int(initial_metrics["tp"]),
                    int(initial_metrics["fn"]),
                    int(initial_metrics["fp"]),
                    int(initial_metrics["tn"]),
                    f"{initial_metrics['type1_error']:.8f}",
                    f"{initial_metrics['type2_error']:.8f}",
                    f"{initial_metrics['total_error']:.8f}",
                ]
            )
            if args.normal_refine:
                writer.writerow(
                    [
                        "refined",
                        f"{args.method}+normal_refine",
                        ";".join(str(c) for c in sorted(ground_codes)),
                        int(final_metrics["tp"]),
                        int(final_metrics["fn"]),
                        int(final_metrics["fp"]),
                        int(final_metrics["tn"]),
                        f"{final_metrics['type1_error']:.8f}",
                        f"{final_metrics['type2_error']:.8f}",
                        f"{final_metrics['total_error']:.8f}",
                    ]
                )
        print(f"评估结果已导出: {metrics_path.resolve()}")

    if not args.no_vis:
        ground_vis = copy.deepcopy(ground)
        non_ground_vis = copy.deepcopy(non_ground)
        ground_vis.paint_uniform_color([0.0, 0.8, 0.0])
        non_ground_vis.paint_uniform_color([1.0, 0.1, 0.1])
        o3d.visualization.draw_geometries(
            [ground_vis, non_ground_vis],
            window_name="Ground (Green) vs Non-Ground (Red)",
            width=1200,
            height=750,
        )


if __name__ == "__main__":
    main()
