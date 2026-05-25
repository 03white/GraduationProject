import copy
import threading
import traceback
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import laspy
import numpy as np
import open3d as o3d

from csf_cr import load_csf_cr_model, refine_csf_ground_with_rf_model
from main import (
    evaluate_ground_filter,
    load_las_to_open3d,
    parse_ground_class_codes,
    segment_ground_csf,
    segment_ground_ransac,
)
from morphological import segment_ground_morphological, estimate_optimal_cell_size


class LasCsfGui:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("LAS 地面分割 — CSF / 随机森林 / 评估")
        self.root.minsize(780, 720)
        self.root.geometry("840x780")

        self.las_path: Path | None = None
        self.las_data = None
        self.pcd = None
        self.ground = None
        self.non_ground = None
        self.ground_indices: list[int] = []
        self.rf_model_path: Path | None = None
        self._run_lock = threading.Lock()

        self.create_widgets()

    def create_widgets(self) -> None:
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill=tk.BOTH, expand=True)

        # —— 数据 ——
        lf_data = ttk.LabelFrame(outer, text="数据", padding=8)
        lf_data.pack(fill=tk.X, pady=(0, 8))
        ttk.Button(lf_data, text="加载 LAS 文件…", command=self.load_las).grid(row=0, column=0, sticky="w")
        self.file_label = ttk.Label(lf_data, text="未加载", wraplength=640)
        self.file_label.grid(row=0, column=1, sticky="w", padx=(12, 0))
        self.point_count_label = ttk.Label(lf_data, text="点数：—")
        self.point_count_label.grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))

        # —— 地面分割 ——
        lf_seg = ttk.LabelFrame(outer, text="地面分割", padding=8)
        lf_seg.pack(fill=tk.X, pady=(0, 8))
        self.method_var = tk.StringVar(value="csf")
        ttk.Label(lf_seg, text="算法").grid(row=0, column=0, sticky="w")
        ttk.Combobox(
            lf_seg,
            textvariable=self.method_var,
            values=["csf", "ransac", "morph"],
            state="readonly",
            width=12,
        ).grid(row=0, column=1, sticky="w", padx=(8, 0))
        ttk.Label(lf_seg, text="（随机森林仅支持 CSF）", foreground="gray").grid(
            row=0, column=2, sticky="w", padx=(12, 0)
        )

        self.create_parameter_row(lf_seg, 1, "CSF 布料分辨率", "0.5", 0)
        self.create_parameter_row(lf_seg, 1, "刚度 (1–3)", "3", 1)
        self.create_parameter_row(lf_seg, 1, "分类阈值", "0.5", 2)
        self.create_parameter_row(lf_seg, 2, "CSF 迭代次数", "500", 0)
        self.smooth_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(lf_seg, text="坡度平滑", variable=self.smooth_var).grid(
            row=2, column=2, columnspan=2, sticky="w", padx=(8, 0)
        )

        # —— 形态学参数（仅当算法=morph） ——
        ttk.Separator(lf_seg, orient=tk.HORIZONTAL).grid(row=3, column=0, columnspan=4, sticky="ew", pady=(8, 6))
        ttk.Label(lf_seg, text="形态学参数（算法=morph 有效）", foreground="gray").grid(row=4, column=0, sticky="w")
        self.create_parameter_row(lf_seg, 5, "网格分辨率 cell_size", "1.0", 0)
        self.create_parameter_row(lf_seg, 5, "最大窗口 max_window_size", "20.0", 1)
        self.create_parameter_row(lf_seg, 6, "坡度阈值 slope_threshold", "0.3", 0)
        self.create_parameter_row(lf_seg, 6, "初始高差 initial_distance", "0.5", 1)
        self.create_parameter_row(lf_seg, 7, "最大高差 max_distance", "3.0", 0)
        self.create_parameter_row(lf_seg, 7, "窗口增长 base_factor", "1.2", 1)
        self.morph_exponential_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(lf_seg, text="指数增长窗口", variable=self.morph_exponential_var).grid(
            row=8, column=0, columnspan=2, sticky="w", padx=(4, 0), pady=(4, 0)
        )

        # —— 随机森林 ——
        lf_rf = ttk.LabelFrame(outer, text="随机森林精修（CSF 之后）", padding=8)
        lf_rf.pack(fill=tk.X, pady=(0, 8))

        self.csf_rf_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            lf_rf,
            text="启用 CSF + 随机森林二次分类",
            variable=self.csf_rf_var,
            command=self._sync_rf_widget_states,
        ).grid(row=0, column=0, columnspan=4, sticky="w")

        self.rf_detail = ttk.Frame(lf_rf)
        self.rf_detail.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(8, 0))
        lf_rf.columnconfigure(0, weight=1)

        fr_model = ttk.Frame(self.rf_detail)
        fr_model.grid(row=0, column=0, sticky="ew", pady=(0, 0))
        self.rf_detail.columnconfigure(0, weight=1)
        self.btn_select_rf_model = ttk.Button(fr_model, text="选择 .joblib 模型…", command=self.select_rf_model)
        self.btn_select_rf_model.pack(side=tk.LEFT)
        self.rf_model_path_var = tk.StringVar(value="")
        self.rf_model_path_entry = ttk.Entry(
            fr_model,
            textvariable=self.rf_model_path_var,
            state="readonly",
            width=72,
        )
        self.rf_model_path_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(8, 0))

        self.rf_mode_hint = ttk.Label(self.rf_detail, text="", wraplength=780, foreground="gray")
        self.rf_mode_hint.grid(row=1, column=0, sticky="w", pady=(6, 0))

        fr_recover = ttk.Frame(self.rf_detail)
        fr_recover.grid(row=2, column=0, sticky="w", pady=(10, 0))
        self.rf_recover_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(fr_recover, text="RF 补回邻近地面点", variable=self.rf_recover_var).pack(side=tk.LEFT)
        ttk.Label(fr_recover, text="补回半径").pack(side=tk.LEFT, padx=(16, 4))
        self.param_RF_补回半径 = ttk.Entry(fr_recover, width=10)
        self.param_RF_补回半径.insert(0, "0.5")
        self.param_RF_补回半径.pack(side=tk.LEFT)

        fr_rf_p = ttk.Frame(self.rf_detail)
        fr_rf_p.grid(row=3, column=0, sticky="w", pady=(8, 0))
        ttk.Label(fr_rf_p, text="地面概率阈值").pack(side=tk.LEFT)
        ttk.Label(fr_rf_p, text="(留空=硬分类；填 0.35~0.45 可多留地面、降一类)", foreground="gray").pack(
            side=tk.LEFT, padx=(8, 0)
        )
        self.param_RF_地面概率阈值 = ttk.Entry(fr_rf_p, width=10)
        self.param_RF_地面概率阈值.pack(side=tk.LEFT, padx=(12, 0))

        # —— 评估 ——
        lf_eval = ttk.LabelFrame(outer, text="误差评估（可选）", padding=8)
        lf_eval.pack(fill=tk.X, pady=(0, 8))
        self.eval_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            lf_eval,
            text="使用 LAS 的 classification 与下方「地面类别」计算 Type I / II 等",
            variable=self.eval_var,
        ).grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(lf_eval, text="真值中的地面类别（逗号分隔）").grid(row=1, column=0, sticky="w", pady=(8, 0))
        self.ground_class_entry = ttk.Entry(lf_eval, width=24)
        self.ground_class_entry.insert(0, "2")
        self.ground_class_entry.grid(row=1, column=1, sticky="w", padx=(8, 0), pady=(8, 0))
        ttk.Label(lf_eval, text="仅在勾选「误差评估」时需要，用于与 classification 对比", foreground="gray").grid(
            row=1, column=2, sticky="w", padx=(12, 0), pady=(8, 0)
        )

        # —— 操作 ——
        fr_btn = ttk.Frame(outer)
        fr_btn.pack(fill=tk.X, pady=(0, 8))
        self.run_button = ttk.Button(fr_btn, text="运行算法", command=self.on_run_clicked)
        self.run_button.pack(side=tk.LEFT, padx=(0, 8))
        self.show_button = ttk.Button(fr_btn, text="显示结果点云", command=self.show_result_cloud, state=tk.DISABLED)
        self.show_button.pack(side=tk.LEFT)

        self.status_text = tk.Text(outer, width=96, height=14, state=tk.DISABLED, wrap=tk.WORD)
        self.status_text.pack(fill=tk.BOTH, expand=True)

        self.csf_rf_var.trace_add("write", lambda *_: self._sync_rf_widget_states())
        self._sync_rf_widget_states()
        self._append_welcome_hint()

    def _append_welcome_hint(self) -> None:
        self.status_text.config(state=tk.NORMAL)
        self.status_text.insert(
            tk.END,
            "提示：预训练模型请先在项目目录运行：python train_csf_cr_rf.py -i 训练.las -o models\\rf.joblib\n\n",
        )
        self.status_text.config(state=tk.DISABLED)

    def _sync_rf_widget_states(self) -> None:
        rf_on = self.csf_rf_var.get()

        def walk(widget: tk.Misc, st: str) -> None:
            for c in widget.winfo_children():
                if isinstance(c, (ttk.Frame, ttk.LabelFrame)):
                    walk(c, st)
                elif isinstance(c, (ttk.Checkbutton, ttk.Button, ttk.Entry, ttk.Combobox)):
                    try:
                        c.config(state=st)  # type: ignore[arg-type]
                    except tk.TclError:
                        pass

        walk(self.rf_detail, tk.NORMAL if rf_on else tk.DISABLED)

        if not rf_on:
            self.rf_mode_hint.config(text="勾选「启用 CSF + 随机森林」后，请选择离线训练得到的 .joblib 模型。")
            return

        self.btn_select_rf_model.config(state=tk.NORMAL)
        self.rf_model_path_entry.config(state="readonly")
        self.rf_mode_hint.config(
            text="使用 train_csf_cr_rf.py 生成的 .joblib；特征半径与邻域点数已写入模型。"
            " 若训练时使用了 intensity，当前 LAS 也需包含 intensity。"
        )

    def select_rf_model(self) -> None:
        path = filedialog.askopenfilename(
            title="选择 RF 模型",
            filetypes=[
                ("Joblib", "*.joblib"),
                ("Pickle", "*.pkl"),
                ("所有文件", "*"),
            ],
        )
        if not path:
            return
        self.rf_model_path = Path(path)
        self.rf_model_path_var.set(str(self.rf_model_path.resolve()))
        self.update_status(f"已选择模型: {self.rf_model_path}\n")

    def create_parameter_row(self, frame: ttk.Frame, row: int, label: str, default: str, column: int) -> None:
        ttk.Label(frame, text=label).grid(row=row, column=column * 2, sticky="w", pady=2)
        entry = ttk.Entry(frame, width=12)
        entry.insert(0, default)
        entry.grid(row=row, column=column * 2 + 1, sticky="w", padx=4, pady=2)
        safe_name = (
            label.replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace("-", "_")
            .replace(".", "_")
            .replace("–", "_")
        )
        setattr(self, f"param_{safe_name}", entry)

    def load_las(self) -> None:
        path = filedialog.askopenfilename(
            title="选择 LAS 文件",
            filetypes=[("LAS files", "*.las"), ("所有文件", "*")],
        )
        if not path:
            return

        try:
            self.las_path = Path(path)
            self.las_data = laspy.read(self.las_path)
            self.pcd = load_las_to_open3d(self.las_path)
            self.ground = None
            self.non_ground = None
            self.ground_indices = []
            self.update_status(f"已加载 LAS: {self.las_path}\n点数: {len(self.pcd.points):,}\n")
            self.file_label.config(text=str(self.las_path))
            self.point_count_label.config(text=f"点数：{len(self.pcd.points):,}")
        except Exception as exc:
            messagebox.showerror("加载失败", f"读取 LAS 文件失败：{exc}")

    def on_run_clicked(self) -> None:
        if self.pcd is None:
            messagebox.showwarning("未加载文件", "请先加载一个 LAS 文件。")
            return
        if not self._run_lock.acquire(blocking=False):
            messagebox.showwarning("忙", "上一趟计算尚未结束，请稍候再点「运行算法」。")
            return

        self.set_running(True)
        threading.Thread(target=self._run_worker, daemon=True).start()

    def _run_worker(self) -> None:
        try:
            self.run_algorithm()
        finally:
            self._run_lock.release()

    def run_algorithm(self) -> None:
        self.update_status("正在运行算法，请稍候...\n")
        try:
            method = self.method_var.get()
            if self.csf_rf_var.get() and method != "csf":
                raise ValueError("随机森林精修仅在选择「算法：csf」时可用。")
            if method == "csf":
                cloth_resolution = float(self.param_CSF_布料分辨率.get())
                rigidness = int(self.param_刚度_1_3.get())
                class_threshold = float(self.param_分类阈值.get())
                iterations = int(self.param_CSF_迭代次数.get())
                b_sloop_smooth = self.smooth_var.get()

                self.ground, self.non_ground, self.ground_indices = segment_ground_csf(
                    pcd=self.pcd,
                    cloth_resolution=cloth_resolution,
                    rigidness=rigidness,
                    class_threshold=class_threshold,
                    iterations=iterations,
                    b_sloop_smooth=b_sloop_smooth,
                )
                if self.csf_rf_var.get():
                    rf_recover_radius = float(self.param_RF_补回半径.get())
                    raw_p = self.param_RF_地面概率阈值.get().strip()
                    rf_ground_p = float(raw_p) if raw_p else None
                    xyz = np.asarray(self.pcd.points, dtype=np.float64)
                    intensity = (
                        np.asarray(self.las_data.intensity, dtype=np.float64)
                        if hasattr(self.las_data, "intensity")
                        else None
                    )
                    if self.rf_model_path is None or not self.rf_model_path.is_file():
                        raise ValueError("请先点击「选择 .joblib 模型」并指定 train_csf_cr_rf.py 保存的文件。")
                    model = load_csf_cr_model(self.rf_model_path)
                    self.ground_indices = refine_csf_ground_with_rf_model(
                        xyz=xyz,
                        csf_ground_indices=self.ground_indices,
                        model=model,
                        intensity=intensity,
                        recover_from_non_ground=self.rf_recover_var.get(),
                        recover_radius=rf_recover_radius,
                        ground_probability_threshold=rf_ground_p,
                    )
                    self.update_status(
                        f"已加载模型: r={model.feature_radius}, max_nn={model.feature_max_nn}, "
                        f"use_intensity={model.use_intensity}, 训练类别={model.train_ground_codes}, "
                        f"P(地面)阈值={'留空(hard predict)' if rf_ground_p is None else rf_ground_p}\n"
                    )
                    self.ground = self.pcd.select_by_index(self.ground_indices)
                    self.non_ground = self.pcd.select_by_index(self.ground_indices, invert=True)
            else:
                distance_threshold = 0.2
                ransac_n = 3
                num_iterations = 2000
                self.ground, self.non_ground, self.ground_indices = segment_ground_ransac(
                    pcd=self.pcd,
                    distance_threshold=distance_threshold,
                    ransac_n=ransac_n,
                    num_iterations=num_iterations,
                )
            if method == "morph":
                # 形态学滤波参数
                cell_size = float(self.param_网格分辨率_cell_size.get())
                max_window_size = float(self.param_最大窗口_max_window_size.get())
                slope_threshold = float(self.param_坡度阈值_slope_threshold.get())
                initial_distance = float(self.param_初始高差_initial_distance.get())
                max_distance = float(self.param_最大高差_max_distance.get())
                base_factor = float(self.param_窗口增长_base_factor.get())
                exponential = bool(self.morph_exponential_var.get())

                self.ground, self.non_ground, self.ground_indices = segment_ground_morphological(
                    pcd=self.pcd,
                    cell_size=cell_size,
                    max_window_size=max_window_size,
                    slope_threshold=slope_threshold,
                    initial_distance=initial_distance,
                    max_distance=max_distance,
                    base_factor=base_factor,
                    exponential=exponential,
                )

            summary = [
                f"算法: {method.upper()}",
                f"地面点数: {len(self.ground_indices):,}",
                f"非地面点数: {len(self.non_ground.points):,}",
            ]

            if self.eval_var.get():
                summary.append("误差评估…")
                if not hasattr(self.las_data, "classification"):
                    raise ValueError("当前 LAS 文件不包含 classification 字段，无法计算误差。")
                ground_codes = parse_ground_class_codes(self.ground_class_entry.get())
                gt_class = np.asarray(self.las_data.classification)
                gt_is_ground = np.isin(gt_class, list(ground_codes))
                if self.csf_rf_var.get():
                    summary.append("（评估对象为 RF 精修后的地面；对比纯 CSF 请取消 RF 再运行）")
                    summary.append("（真值来自当前 LAS 的 classification 与下方地面类别）")
                metrics = evaluate_ground_filter(
                    total_points=len(self.pcd.points),
                    predicted_ground_indices=self.ground_indices,
                    gt_is_ground=gt_is_ground,
                )
                summary.extend(
                    [
                        f"真值地面类别: {sorted(ground_codes)}",
                        f"Type I Error: {metrics['type1_error']:.6f}",
                        f"Type II Error: {metrics['type2_error']:.6f}",
                        f"Total Error: {metrics['total_error']:.6f}",
                    ]
                )

            self.update_status("\n".join(summary) + "\n")
            if self.ground is not None and self.non_ground is not None:
                self.root.after(0, lambda: self.show_button.config(state=tk.NORMAL))
        except Exception as exc:
            tb = traceback.format_exc()
            self.update_status(f"运行失败：{exc}\n{tb}\n")
            self.root.after(0, lambda: messagebox.showerror("运行错误", f"{exc}\n\n详情已写入下方日志。"))
        finally:
            self.set_running(False)

    def show_result_cloud(self) -> None:
        if self.ground is None or self.non_ground is None:
            messagebox.showwarning("结果未生成", "请先运行算法，然后再显示结果点云。")
            return

        try:
            ground_vis = copy.deepcopy(self.ground)
            non_ground_vis = copy.deepcopy(self.non_ground)
            ground_vis.paint_uniform_color([0.0, 0.8, 0.0])
            non_ground_vis.paint_uniform_color([1.0, 0.0, 0.0])
            title = "CSF 结果：绿色=地面，红色=非地面"
            self.update_status(
                "正在打开点云窗口…\n"
                "操作提示：左键拖动多为旋转；平移请试 Ctrl+左键拖动，或鼠标中键拖动；滚轮缩放。"
                " 若为旧版小窗口，在窗口为当前焦点时按 H 可打印键鼠帮助。\n"
            )
            # 新版 draw()（O3DVisualizer）交互通常更直观；旧版 draw_geometries 平移需 Ctrl/中键，易被误认为不能平移
            draw_modern = getattr(o3d.visualization, "draw", None)
            if callable(draw_modern):
                try:
                    draw_modern(
                        [ground_vis, non_ground_vis],
                        title=title,
                        width=1280,
                        height=720,
                    )
                    return
                except Exception as exc_draw:
                    self.update_status(f"新式可视化窗口打开失败，已回退到旧版：{exc_draw}\n")
            o3d.visualization.draw_geometries(
                [ground_vis, non_ground_vis],
                window_name=title,
                width=1280,
                height=720,
            )
        except Exception as exc:
            messagebox.showerror("显示失败", f"显示点云时出错：{exc}")

    def update_status(self, message: str) -> None:
        if threading.current_thread() is not threading.main_thread():
            self.root.after(0, self.update_status, message)
            return

        self.status_text.config(state=tk.NORMAL)
        self.status_text.insert(tk.END, message + "\n")
        self.status_text.see(tk.END)
        self.status_text.config(state=tk.DISABLED)

    def set_running(self, running: bool) -> None:
        if threading.current_thread() is not threading.main_thread():
            self.root.after(0, self.set_running, running)
            return

        self.run_button.config(state=tk.DISABLED if running else tk.NORMAL)
        self.show_button.config(state=tk.DISABLED if running or self.ground is None else tk.NORMAL)


def main() -> None:
    root = tk.Tk()
    LasCsfGui(root)
    root.mainloop()


if __name__ == "__main__":
    main()
