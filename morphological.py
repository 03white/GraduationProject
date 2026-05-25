"""
形态学地面滤波模块
基于渐进形态学滤波器的点云地面分割算法
参考：Zhang et al. (2003) - A Progressive Morphological Filter for Removing Nonground Measurements From Airborne LIDAR Data
"""

import numpy as np
from typing import Tuple, Optional
import open3d as o3d
from dataclasses import dataclass
import warnings


@dataclass
class MorphFilterParams:
    """形态学滤波参数"""
    cell_size: float = 1.0  # 网格分辨率（米）
    max_window_size: float = 20.0  # 最大滤波窗口（米）
    slope_threshold: float = 0.3  # 坡度阈值
    initial_distance: float = 0.5  # 初始高差阈值（米）
    max_distance: float = 3.0  # 最大高差阈值（米）
    base_factor: float = 1.2  # 窗口增长因子
    exponential: bool = False  # 是否使用指数增长窗口


def create_grid_from_points(
    xyz: np.ndarray,
    cell_size: float = 1.0,
) -> Tuple[np.ndarray, Tuple[float, float], Tuple[int, int]]:
    """
    将点云投影到规则网格
    
    Args:
        xyz: (N, 3) 点云坐标数组
        cell_size: 网格分辨率
        
    Returns:
        grid: 网格高程（最小高程）
        grid_origin: (min_x, min_y)
        grid_shape: (rows, cols)
    """
    if xyz is None or xyz.size == 0:
        raise ValueError("xyz 为空，无法创建网格，请传入至少一个点。")

    min_x, min_y = np.min(xyz[:, :2], axis=0)
    max_x, max_y = np.max(xyz[:, :2], axis=0)
    
    cols = int(np.ceil((max_x - min_x) / cell_size)) + 1
    rows = int(np.ceil((max_y - min_y) / cell_size)) + 1
    
    # 初始化网格为无穷大
    grid = np.full((rows, cols), np.inf)
    
    # 将点分配到网格并取最小高程
    for i in range(len(xyz)):
        x, y, z = xyz[i]
        col = int((x - min_x) / cell_size)
        row = int((y - min_y) / cell_size)
        if 0 <= row < rows and 0 <= col < cols:
            if z < grid[row, col]:
                grid[row, col] = z
    
    return grid, (float(min_x), float(min_y)), (rows, cols)


def morphological_opening(
    grid: np.ndarray,
    window_size: int,
    direction: str = 'erosion_first'
) -> np.ndarray:
    """
    形态学开运算（腐蚀+膨胀）
    
    Args:
        grid: 输入网格
        window_size: 滤波窗口大小（网格单元数）
        direction: 运算顺序（'erosion_first' 或 'dilation_first'）
        
    Returns:
        滤波后的网格
    """
    if window_size < 1:
        return grid.copy()
    
    from scipy.ndimage import grey_erosion, grey_dilation
    
    # 使用掩码处理无效值
    mask = np.isinf(grid)
    valid_mask = ~mask
    
    if not np.any(valid_mask):
        return grid.copy()
    
    # 创建结构化元素（布尔掩码）
    y, x = np.ogrid[-window_size:window_size+1, -window_size:window_size+1]
    struct = (x * x + y * y <= window_size * window_size)
    
    # 为腐蚀/膨胀准备数据：将无效（inf）单元替换为一个足够大的填充值，避免 NaN 传播
    if np.any(valid_mask):
        fill_val = float(np.nanmax(grid[valid_mask])) + 1.0
    else:
        fill_val = 0.0
    working_grid = np.where(mask, fill_val, grid)
    
    if direction == 'erosion_first':
        # 腐蚀
        eroded = grey_erosion(working_grid, footprint=struct)
        # 膨胀
        opened = grey_dilation(eroded, footprint=struct)
    else:
        # 膨胀
        dilated = grey_dilation(working_grid, footprint=struct)
        # 腐蚀
        opened = grey_erosion(dilated, footprint=struct)
    
    # 恢复无效值为 inf（保持与输入语义一致）
    opened[mask] = np.inf
    
    return opened


def progressive_morphological_filter(
    xyz: np.ndarray,
    params: MorphFilterParams
) -> np.ndarray:
    """
    渐进形态学地面滤波
    
    Args:
        xyz: (N, 3) 输入点云坐标
        params: 滤波参数
        
    Returns:
        ground_mask: (N,) 布尔数组，True表示地面点
    """
    # 处理空输入
    if xyz is None or xyz.size == 0:
        return np.zeros(0, dtype=bool)

    # 创建网格
    grid, (min_x, min_y), (rows, cols) = create_grid_from_points(xyz, params.cell_size)
    
    # 初始化高程差阈值
    elev_threshold = params.initial_distance
    
    # 计算最大窗口（网格单元数）
    max_window_cells = int(np.ceil(params.max_window_size / params.cell_size))
    
    # 初始窗口大小
    window_size = 1
    
    # 迭代滤波
    current_grid = grid.copy()
    last_threshold = elev_threshold
    
    while window_size <= max_window_cells:
        # 形态学开运算
        opened_grid = morphological_opening(current_grid, window_size)
        
        # 计算高差
        diff = current_grid - opened_grid
        
        # 识别非地面点（高差超过阈值）
        non_ground_mask = (diff > elev_threshold) & ~np.isinf(current_grid)
        
        # 更新网格（移除非地面点）
        current_grid[non_ground_mask] = opened_grid[non_ground_mask]
        
        # 记录本次使用的阈值（用于最终判定）
        last_threshold = elev_threshold

        # 更新阈值和窗口
        if params.exponential:
            elev_threshold = params.initial_distance * (params.base_factor ** window_size)
            window_size = max(1, int(window_size * params.base_factor))
        else:
            elev_threshold = min(
                elev_threshold + params.slope_threshold * params.cell_size * window_size,
                params.max_distance,
            )
            window_size += 1
    
    # 生成最终地面掩码
    ground_mask = np.zeros(len(xyz), dtype=bool)
    
    final_threshold = last_threshold

    for i in range(len(xyz)):
        x, y, z = xyz[i]
        col = int((x - min_x) / params.cell_size)
        row = int((y - min_y) / params.cell_size)
        
        if 0 <= row < rows and 0 <= col < cols:
            grid_elev = current_grid[row, col]
            if not np.isinf(grid_elev):
                # 允许一定的高差容差
                if z - grid_elev < final_threshold:
                    ground_mask[i] = True
    
    return ground_mask


def segment_ground_morphological(
    pcd: o3d.geometry.PointCloud,
    cell_size: float = 1.0,
    max_window_size: float = 20.0,
    slope_threshold: float = 0.3,
    initial_distance: float = 0.5,
    max_distance: float = 3.0,
    base_factor: float = 1.2,
    exponential: bool = False,
    return_mask: bool = False
) -> Tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud, list]:
    """
    使用形态学方法分割地面点云
    
    Args:
        pcd: Open3D 点云对象
        cell_size: 网格分辨率（米）
        max_window_size: 最大滤波窗口（米）
        slope_threshold: 坡度阈值
        initial_distance: 初始高差阈值（米）
        max_distance: 最大高差阈值（米）
        base_factor: 窗口增长因子（仅指数模式）
        exponential: 是否使用指数增长窗口
        return_mask: 是否返回掩码
        
    Returns:
        ground_cloud: 地面点云
        non_ground_cloud: 非地面点云
        ground_indices: 地面点索引列表
    """
    xyz = np.asarray(pcd.points, dtype=np.float64)
    
    params = MorphFilterParams(
        cell_size=cell_size,
        max_window_size=max_window_size,
        slope_threshold=slope_threshold,
        initial_distance=initial_distance,
        max_distance=max_distance,
        base_factor=base_factor,
        exponential=exponential
    )
    
    ground_mask = progressive_morphological_filter(xyz, params)
    
    ground_indices = np.where(ground_mask)[0].tolist()
    
    ground_cloud = pcd.select_by_index(ground_indices)
    non_ground_cloud = pcd.select_by_index(ground_indices, invert=True)
    
    return ground_cloud, non_ground_cloud, ground_indices


def estimate_optimal_cell_size(xyz: np.ndarray) -> float:
    """
    根据点密度估计最优网格分辨率
    
    Args:
        xyz: 点云坐标数组
        
    Returns:
        建议的网格分辨率
    """
    from scipy.spatial import cKDTree
    
    # 采样计算平均点间距
    n_samples = min(10000, len(xyz))
    if len(xyz) > n_samples:
        indices = np.random.choice(len(xyz), n_samples, replace=False)
        sample_xyz = xyz[indices]
    else:
        sample_xyz = xyz
    
    tree = cKDTree(sample_xyz[:, :2])
    distances, _ = tree.query(sample_xyz[:, :2], k=2)
    avg_distance = np.mean(distances[:, 1])
    
    # 建议网格分辨率为平均点间距的 2-3 倍
    suggested_cell_size = avg_distance * 2.5
    
    # 限制在合理范围内
    suggested_cell_size = np.clip(suggested_cell_size, 0.1, 5.0)
    
    return float(suggested_cell_size)