"""
CSF-CR 随机森林：邻域几何特征、离线训练与加载推理。

用「已带 classification 的 LAS」训练（例如经 CSF 标注的 `*_train.las`）::

    python train_csf_cr_rf.py -i output/你的数据.las -o models/rf.joblib --ground-class-codes 2

其中 ``--ground-class-codes`` 必须与 LAS 里「地面」的类别码一致（与 ``fix_classification_only`` 默认一致时为 ``2``）。
推理：``load_csf_cr_model`` + ``refine_csf_ground_with_rf_model``（见 ``las_csf_gui``）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import open3d as o3d


CSF_CR_RF_MODEL_FORMAT = "csf_cr_rf_v1"

# 推理时对 CSF 地面点分批提取特征并 predict，降低单次大矩阵与 sklearn 的峰值内存（百万级点云易 OOM 或被系统杀进程）
_DEFAULT_RF_INFER_CHUNK = 50_000


@dataclass
class CsfCrConfig:
    feature_radius: float = 1.0
    feature_max_nn: int = 40
    train_max_points: int = 200_000
    n_estimators: int = 100
    random_state: int = 42
    recover_from_non_ground: bool = False
    recover_radius: float = 0.5


@dataclass
class CsfCrSavedModel:
    """训练完成后保存的随机森林模型及与特征提取一致的元数据。"""

    classifier: Any
    feature_radius: float
    feature_max_nn: int
    use_intensity: bool
    train_ground_codes: tuple[int, ...] = ()


def _as_ground_mask(classification: np.ndarray, ground_codes: Iterable[int]) -> np.ndarray:
    ground_codes = list(ground_codes)
    if not ground_codes:
        raise ValueError("ground_codes 不能为空。")
    return np.isin(classification, ground_codes)


def _extract_features(
    xyz: np.ndarray,
    indices: np.ndarray,
    radius: float,
    max_nn: int,
    intensity: np.ndarray | None = None,
) -> np.ndarray:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    tree = o3d.geometry.KDTreeFlann(pcd)

    base_dim = 8
    dim = base_dim + (1 if intensity is not None else 0)
    feats = np.zeros((len(indices), dim), dtype=np.float64)

    for row, i in enumerate(np.asarray(indices, dtype=np.int64)):
        pt = xyz[i]
        _, nn_idx, _ = tree.search_hybrid_vector_3d(pt, radius, max_nn)
        nn_idx = np.asarray(nn_idx, dtype=np.int64)
        k = len(nn_idx)
        feats[row, 0] = pt[2]
        feats[row, 7] = float(k)
        if k < 3:
            if intensity is not None:
                feats[row, base_dim] = float(intensity[i])
            continue

        neigh = xyz[nn_idx]
        z = neigh[:, 2]
        feats[row, 1] = pt[2] - float(np.mean(z))
        feats[row, 2] = float(np.std(z))
        feats[row, 3] = float(np.max(z) - np.min(z))

        centered = neigh - np.mean(neigh, axis=0, keepdims=True)
        cov = (centered.T @ centered) / max(k - 1, 1)
        evals = np.linalg.eigvalsh(cov)
        evals = np.sort(evals)[::-1]
        lam1 = max(float(evals[0]), 1e-9)
        lam2, lam3 = float(evals[1]), float(evals[2])
        s = lam1 + lam2 + lam3 + 1e-12
        feats[row, 4] = lam1 / s
        feats[row, 5] = lam2 / s
        feats[row, 6] = lam3 / s

        if intensity is not None:
            feats[row, base_dim] = float(np.mean(intensity[nn_idx]))

    return feats


def _rf_ground_proba_column(clf: Any) -> int:
    """训练使用 0=非地面、1=地面；返回 predict_proba 中「地面」类所在列下标。"""
    classes = np.asarray(clf.classes_)
    if classes.size < 2:
        raise ValueError("随机森林不是二分类模型，无法使用地面概率阈值。")
    flat = classes.reshape(-1)
    for i, lab in enumerate(flat):
        if lab == 1 or lab is True:
            return int(i)
    raise ValueError(
        f"无法从 classes_={classes!r} 推断地面类列；请确认训练标签中地面为 1（或 True）。"
    )


def _predict_ground_mask_in_chunks(
    clf: Any,
    *,
    xyz: np.ndarray,
    indices: np.ndarray,
    radius: float,
    max_nn: int,
    intensity: np.ndarray | None,
    chunk_size: int,
    ground_probability_threshold: float | None = None,
) -> np.ndarray:
    """对 indices 分批提特征后分类；threshold 为 None 时用 predict，否则 P(地面)>=threshold 判为地面。"""
    n = len(indices)
    out = np.zeros(n, dtype=bool)
    ground_col: int | None = None
    if ground_probability_threshold is not None:
        ground_col = _rf_ground_proba_column(clf)
    for start in range(0, n, chunk_size):
        sl = indices[start : start + chunk_size]
        X = _extract_features(
            xyz=xyz,
            indices=sl,
            radius=radius,
            max_nn=max_nn,
            intensity=intensity,
        )
        if ground_col is None:
            out[start : start + len(sl)] = clf.predict(X).astype(bool)
        else:
            proba = clf.predict_proba(X)[:, ground_col]
            out[start : start + len(sl)] = proba >= ground_probability_threshold
    return out


def _train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int,
    random_state: int,
) -> Any:
    try:
        from sklearn.ensemble import RandomForestClassifier
    except ImportError as exc:
        raise ImportError("请先安装 scikit-learn: pip install scikit-learn") from exc

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)
    return clf


def _sample_training_indices(
    gt_is_ground: np.ndarray,
    train_cap: int,
    random_state: int,
) -> np.ndarray:
    n_total = gt_is_ground.shape[0]
    all_idx = np.arange(n_total, dtype=np.int64)
    pos_idx = all_idx[gt_is_ground == 1]
    neg_idx = all_idx[gt_is_ground == 0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        raise ValueError("训练标签只有单一类别，无法训练随机森林。")

    train_cap = min(train_cap, n_total)
    n_pos = min(len(pos_idx), train_cap // 2)
    n_neg = min(len(neg_idx), train_cap - n_pos)
    if n_pos < 50 or n_neg < 50:
        raise ValueError("训练样本过少，建议检查 ground_codes 或增大样本。")

    rng = np.random.default_rng(random_state)
    train_idx = np.concatenate(
        [
            rng.choice(pos_idx, size=n_pos, replace=False),
            rng.choice(neg_idx, size=n_neg, replace=False),
        ]
    )
    rng.shuffle(train_idx)
    return train_idx


def train_csf_cr_model_from_las(
    las_path: Path,
    ground_codes: set[int],
    config: CsfCrConfig | None = None,
) -> CsfCrSavedModel:
    """
    使用 LAS 中 classification 作为标签，在整幅点云上采样训练随机森林，
    返回可序列化的模型对象（不含 recover 逻辑，recover 在推理时配置）。
    """
    import laspy

    cfg = config or CsfCrConfig()
    las = laspy.read(las_path)
    if not hasattr(las, "classification"):
        raise ValueError("训练需要 LAS 包含 classification 字段。")
    xyz = np.vstack((las.x, las.y, las.z)).T.astype(np.float64)
    classification = np.asarray(las.classification)
    if xyz.shape[0] != classification.shape[0]:
        raise ValueError("点数与 classification 长度不一致。")

    intensity: np.ndarray | None = None
    use_intensity = False
    if hasattr(las, "intensity"):
        intensity = np.asarray(las.intensity, dtype=np.float64)
        use_intensity = True

    gt_is_ground = _as_ground_mask(classification, ground_codes).astype(np.int8)
    train_idx = _sample_training_indices(gt_is_ground, cfg.train_max_points, cfg.random_state)

    X_train = _extract_features(
        xyz=xyz,
        indices=train_idx,
        radius=cfg.feature_radius,
        max_nn=cfg.feature_max_nn,
        intensity=intensity if use_intensity else None,
    )
    y_train = gt_is_ground[train_idx]

    clf = _train_random_forest(X_train, y_train, cfg.n_estimators, cfg.random_state)

    return CsfCrSavedModel(
        classifier=clf,
        feature_radius=cfg.feature_radius,
        feature_max_nn=cfg.feature_max_nn,
        use_intensity=use_intensity,
        train_ground_codes=tuple(sorted(ground_codes)),
    )


def save_csf_cr_model(model: CsfCrSavedModel, path: Path) -> None:
    try:
        import joblib
    except ImportError as exc:
        raise ImportError("保存模型需要 joblib（通常随 scikit-learn 安装）：pip install joblib") from exc

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "format": CSF_CR_RF_MODEL_FORMAT,
            "model": model,
        },
        path,
    )


def load_csf_cr_model(path: Path) -> CsfCrSavedModel:
    try:
        import joblib
    except ImportError as exc:
        raise ImportError("加载模型需要 joblib：pip install joblib") from exc

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到模型文件: {path.resolve()}")

    data = joblib.load(path)
    if isinstance(data, CsfCrSavedModel):
        return data
    if isinstance(data, dict) and data.get("format") == CSF_CR_RF_MODEL_FORMAT:
        model = data.get("model")
        if isinstance(model, CsfCrSavedModel):
            return model
    raise ValueError(
        "无法识别的模型文件格式。请使用本项目的 train_csf_cr_rf.py 或 save_csf_cr_model 保存的 .joblib。"
    )


def refine_csf_ground_with_rf_model(
    *,
    xyz: np.ndarray,
    csf_ground_indices: list[int],
    model: CsfCrSavedModel,
    intensity: np.ndarray | None = None,
    recover_from_non_ground: bool = False,
    recover_radius: float = 0.5,
    inference_chunk_size: int = _DEFAULT_RF_INFER_CHUNK,
    ground_probability_threshold: float | None = None,
) -> list[int]:
    """
    使用已训练的 CsfCrSavedModel 对 CSF 地面点做二次分类；可选补回邻近地面点。
    特征半径与邻域点数必须与训练时一致（已保存在 model 中）。

    inference_chunk_size：对地面点/候选点分批推理，大点云请勿过大单次矩阵以免内存不足。

    ground_probability_threshold：若为 None，与旧版一致使用 ``predict`` 硬分类；若为 (0,1] 内浮点数，
    则当 P(地面类) >= 阈值时保留为地面。**适当调低**（如 0.35～0.45）可多保留 CSF 地面点，利于降低一类误差，
    二类误差可能略升，建议在验证集上扫点选取。
    """
    if inference_chunk_size < 256:
        raise ValueError("inference_chunk_size 过小，建议至少 256。")
    if xyz.shape[0] == 0:
        return []
    if not csf_ground_indices:
        return []

    if model.use_intensity:
        if intensity is None:
            raise ValueError("当前模型训练时使用了 intensity，推理时必须提供与点数对齐的 intensity。")
        if intensity.shape[0] != xyz.shape[0]:
            raise ValueError("intensity 长度与 xyz 点数不一致。")
    else:
        intensity = None

    clf = model.classifier
    # GUI/后台线程里 n_jobs=-1 的 predict 在 Windows 上可能触发 loky 多进程与 Tk 冲突导致无栈退出
    if hasattr(clf, "set_params"):
        try:
            clf.set_params(n_jobs=1)
        except (ValueError, TypeError):
            pass
    r = model.feature_radius
    max_nn = model.feature_max_nn

    gpt = ground_probability_threshold
    if gpt is not None:
        gpt = float(gpt)
        if not (0.0 < gpt <= 1.0):
            raise ValueError("ground_probability_threshold 须在区间 (0, 1] 内，例如 0.4。")

    csf_ground = np.asarray(csf_ground_indices, dtype=np.int64)
    mask_g = _predict_ground_mask_in_chunks(
        clf,
        xyz=xyz,
        indices=csf_ground,
        radius=r,
        max_nn=max_nn,
        intensity=intensity,
        chunk_size=inference_chunk_size,
        ground_probability_threshold=gpt,
    )
    keep_ground = csf_ground[mask_g].tolist()

    if not recover_from_non_ground or recover_radius <= 0:
        keep_ground.sort()
        return keep_ground

    n_total = xyz.shape[0]
    csf_ground_set = set(csf_ground.tolist())
    non_ground = np.array([i for i in range(n_total) if i not in csf_ground_set], dtype=np.int64)
    if non_ground.size == 0:
        keep_ground.sort()
        return keep_ground

    g_xyz = xyz[csf_ground]
    g_pcd = o3d.geometry.PointCloud()
    g_pcd.points = o3d.utility.Vector3dVector(g_xyz)
    g_tree = o3d.geometry.KDTreeFlann(g_pcd)

    candidates: list[int] = []
    r2 = recover_radius * recover_radius
    for i in non_ground:
        _, _, dist2 = g_tree.search_knn_vector_3d(xyz[i], 1)
        if dist2 and float(dist2[0]) <= r2:
            candidates.append(int(i))

    if not candidates:
        keep_ground.sort()
        return keep_ground

    cand_arr = np.asarray(candidates, dtype=np.int64)
    mask_c = _predict_ground_mask_in_chunks(
        clf,
        xyz=xyz,
        indices=cand_arr,
        radius=r,
        max_nn=max_nn,
        intensity=intensity,
        chunk_size=inference_chunk_size,
        ground_probability_threshold=gpt,
    )
    recovered = cand_arr[mask_c].tolist()
    merged = sorted(set(keep_ground) | set(recovered))
    return merged
