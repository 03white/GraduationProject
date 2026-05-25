"""
离线训练 CSF-CR 随机森林模型并保存为 .joblib，供 las_csf_gui 等仅做推理加载。

训练数据：LAS 中的 classification 字段 + --ground-class-codes 指定哪些类为地面真值。
若 LAS 含 intensity，特征维度会自动包含强度（与旧版现场训练行为一致）。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from csf_cr import CsfCrConfig, save_csf_cr_model, train_csf_cr_model_from_las
from main import parse_ground_class_codes


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 CSF-CR 随机森林并保存模型 (.joblib)")
    parser.add_argument("--input", "-i", type=Path, required=True, help="带 classification 的训练用 LAS")
    parser.add_argument("--output", "-o", type=Path, required=True, help="输出 .joblib 路径")
    parser.add_argument(
        "--ground-class-codes",
        type=str,
        default="2",
        help="视为地面真值的 classification，逗号分隔，默认 2",
    )
    parser.add_argument("--feature-radius", type=float, default=1.0, help="特征提取邻域半径")
    parser.add_argument("--feature-max-nn", type=int, default=40, help="特征提取最大邻域点数")
    parser.add_argument("--train-max-points", type=int, default=200_000, help="训练采样点数上限")
    parser.add_argument("--n-estimators", type=int, default=100, help="随机森林树数量")
    parser.add_argument("--random-state", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"找不到输入: {args.input.resolve()}")

    ground_codes = parse_ground_class_codes(args.ground_class_codes)
    cfg = CsfCrConfig(
        feature_radius=args.feature_radius,
        feature_max_nn=args.feature_max_nn,
        train_max_points=args.train_max_points,
        n_estimators=args.n_estimators,
        random_state=args.random_state,
    )

    print(f"读取训练数据: {args.input.resolve()}")
    model = train_csf_cr_model_from_las(args.input, ground_codes, cfg)
    save_csf_cr_model(model, args.output)

    print("训练完成，已保存模型。")
    print(f"  路径: {args.output.resolve()}")
    print(f"  特征半径: {model.feature_radius}, 最大邻域点数: {model.feature_max_nn}")
    print(f"  使用 intensity 特征: {model.use_intensity}")
    print(f"  训练用地面类别: {model.train_ground_codes}")


if __name__ == "__main__":
    main()
