from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from infer_onnx import build_session, infer_array, is_supported_input, load_rgb, resolve_tile_batch_size, save_rgb

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD

    DND_AVAILABLE = True
except Exception:
    DND_FILES = None
    TkinterDnD = None
    DND_AVAILABLE = False


APP_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = APP_ROOT / "model"
DEFAULT_BATCHED_MODEL = DEFAULT_MODEL_DIR / "quality_15ms_best_batched.onnx"
DEFAULT_LEGACY_MODEL = DEFAULT_MODEL_DIR / "quality_15ms_best.onnx"
DEFAULT_MODEL = DEFAULT_BATCHED_MODEL if DEFAULT_BATCHED_MODEL.exists() else DEFAULT_LEGACY_MODEL
DEFAULT_OUTPUT = APP_ROOT / "outputs"


@dataclass(frozen=True)
class ImageJob:
    image_path: Path
    source_root: Path
    output_path: Path


def split_typed_paths(text: str) -> list[Path]:
    paths: list[Path] = []
    for line in text.replace(";", "\n").splitlines():
        item = line.strip().strip('"')
        if item:
            paths.append(Path(item))
    return paths


def discover_models() -> list[Path]:
    if not DEFAULT_MODEL_DIR.exists():
        return []
    return sorted(path for path in DEFAULT_MODEL_DIR.rglob("*.onnx") if path.is_file())


def display_model_path(path: Path) -> str:
    try:
        return str(path.relative_to(DEFAULT_MODEL_DIR))
    except ValueError:
        return str(path)


def preferred_model(models: list[Path]) -> Path:
    if DEFAULT_MODEL.exists():
        return DEFAULT_MODEL
    if models:
        return models[0]
    return DEFAULT_MODEL


def resolve_model_path(selection: str) -> Path:
    cleaned = selection.strip().strip('"')
    if not cleaned:
        return DEFAULT_MODEL
    path = Path(cleaned)
    if path.is_absolute():
        return path
    return DEFAULT_MODEL_DIR / path


def iter_images(path: Path) -> list[Path]:
    if path.is_file():
        return [path] if is_supported_input(path) else []
    if path.is_dir():
        return sorted(
            item
            for item in path.rglob("*")
            if item.is_file() and is_supported_input(item)
        )
    return []


def safe_output_name(image_path: Path) -> str:
    return f"{image_path.stem}_restored.png"


def output_path_for(image_path: Path, source_root: Path, output_dir: Path, used: set[Path]) -> Path:
    if source_root.is_dir():
        try:
            relative = image_path.relative_to(source_root)
            candidate = output_dir / source_root.name / relative.with_suffix(".png")
        except ValueError:
            candidate = output_dir / safe_output_name(image_path)
    else:
        candidate = output_dir / safe_output_name(image_path)

    if candidate not in used:
        used.add(candidate)
        return candidate

    index = 2
    while True:
        alt = candidate.with_name(f"{candidate.stem}_{index}{candidate.suffix}")
        if alt not in used:
            used.add(alt)
            return alt
        index += 1


def build_jobs(input_paths: list[Path], output_dir: Path) -> tuple[list[ImageJob], list[str]]:
    jobs: list[ImageJob] = []
    warnings: list[str] = []
    seen_images: set[Path] = set()
    used_outputs: set[Path] = set()

    for raw_path in input_paths:
        path = raw_path.expanduser()
        if not path.exists():
            warnings.append(f"路径不存在: {raw_path}")
            continue
        source_root = path if path.is_dir() else path.parent
        images = iter_images(path)
        if not images:
            warnings.append(f"未找到支持的图片: {raw_path}")
            continue
        for image_path in images:
            resolved_image = image_path.resolve()
            if resolved_image in seen_images:
                continue
            seen_images.add(resolved_image)
            output_path = output_path_for(image_path, source_root, output_dir, used_outputs)
            jobs.append(ImageJob(image_path=image_path, source_root=source_root, output_path=output_path))
    return jobs, warnings


class SISRGui:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("SISR 图像转换")
        self.root.geometry("980x680")
        self.root.minsize(820, 560)

        self.jobs: list[ImageJob] = []
        self.worker_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.is_running = False
        self.model_paths = discover_models()

        self.path_text: tk.Text
        self.model_var = tk.StringVar(value=display_model_path(preferred_model(self.model_paths)))
        self.output_var = tk.StringVar(value=str(DEFAULT_OUTPUT))
        self.device_var = tk.StringVar(value="cpu")
        self.tile_var = tk.IntVar(value=384)
        self.overlap_var = tk.IntVar(value=32)
        self.tile_batch_var = tk.IntVar(value=4)
        self.status_var = tk.StringVar(value="就绪")
        self.count_var = tk.StringVar(value="0 张图片")

        self._build_style()
        self._build_layout()
        self._configure_drop()
        self.root.after(100, self._poll_worker)

    def _build_style(self) -> None:
        style = ttk.Style()
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("TButton", padding=(10, 5))
        style.configure("Accent.TButton", padding=(14, 7))
        style.configure("Drop.TFrame", relief="solid", borderwidth=1)

    def _build_layout(self) -> None:
        outer = ttk.Frame(self.root, padding=14)
        outer.pack(fill=tk.BOTH, expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(2, weight=1)

        input_frame = ttk.LabelFrame(outer, text="输入路径")
        input_frame.grid(row=0, column=0, sticky="ew")
        input_frame.columnconfigure(0, weight=1)

        self.path_text = tk.Text(input_frame, height=4, wrap="none", undo=True)
        self.path_text.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 6))

        button_row = ttk.Frame(input_frame)
        button_row.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 10))
        for index in range(7):
            button_row.columnconfigure(index, weight=0)
        button_row.columnconfigure(7, weight=1)

        ttk.Button(button_row, text="选择图片", command=self._select_files).grid(row=0, column=0, padx=(0, 6))
        ttk.Button(button_row, text="选择文件夹", command=self._select_folder).grid(row=0, column=1, padx=(0, 6))
        ttk.Button(button_row, text="扫描图片", command=self.scan_inputs).grid(row=0, column=2, padx=(0, 6))
        ttk.Button(button_row, text="清空输入", command=self._clear_inputs).grid(row=0, column=3, padx=(0, 6))

        drop_text = "拖入图片或文件夹" if DND_AVAILABLE else "拖放组件未安装"
        self.drop_frame = ttk.Frame(input_frame, style="Drop.TFrame", padding=10)
        self.drop_frame.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 10))
        self.drop_label = ttk.Label(self.drop_frame, text=drop_text, anchor="center")
        self.drop_label.pack(fill=tk.X)

        output_frame = ttk.LabelFrame(outer, text="输出与参数")
        output_frame.grid(row=1, column=0, sticky="ew", pady=(10, 10))
        output_frame.columnconfigure(1, weight=1)

        ttk.Label(output_frame, text="模型").grid(row=0, column=0, sticky="w", padx=10, pady=(10, 6))
        self.model_combo = ttk.Combobox(
            output_frame,
            textvariable=self.model_var,
            values=[display_model_path(path) for path in self.model_paths],
        )
        self.model_combo.grid(row=0, column=1, sticky="ew", pady=(10, 6))
        model_buttons = ttk.Frame(output_frame)
        model_buttons.grid(row=0, column=2, sticky="e", padx=10, pady=(10, 6))
        ttk.Button(model_buttons, text="选择", command=self._select_model_file).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(model_buttons, text="刷新", command=self._refresh_models).pack(side=tk.LEFT)

        ttk.Label(output_frame, text="输出目录").grid(row=1, column=0, sticky="w", padx=10, pady=6)
        ttk.Entry(output_frame, textvariable=self.output_var).grid(row=1, column=1, sticky="ew", pady=6)
        ttk.Button(output_frame, text="选择", command=self._select_output_dir).grid(row=1, column=2, padx=10, pady=6)

        ttk.Label(output_frame, text="设备").grid(row=2, column=0, sticky="w", padx=10, pady=(6, 10))
        ttk.Combobox(
            output_frame,
            textvariable=self.device_var,
            values=("cpu", "gpu"),
            state="readonly",
            width=8,
        ).grid(row=2, column=1, sticky="w", pady=(6, 10))

        params = ttk.Frame(output_frame)
        params.grid(row=2, column=1, sticky="e", pady=(6, 10))
        ttk.Label(params, text="Tile").grid(row=0, column=0, padx=(0, 4))
        ttk.Spinbox(params, from_=128, to=2048, increment=128, textvariable=self.tile_var, width=7).grid(row=0, column=1)
        ttk.Label(params, text="Overlap").grid(row=0, column=2, padx=(12, 4))
        ttk.Spinbox(params, from_=0, to=512, increment=16, textvariable=self.overlap_var, width=7).grid(row=0, column=3)
        ttk.Label(params, text="Batch").grid(row=0, column=4, padx=(12, 4))
        ttk.Spinbox(params, from_=1, to=32, increment=1, textvariable=self.tile_batch_var, width=7).grid(row=0, column=5)

        list_frame = ttk.LabelFrame(outer, text="待转换图片")
        list_frame.grid(row=2, column=0, sticky="nsew")
        list_frame.rowconfigure(0, weight=1)
        list_frame.columnconfigure(0, weight=1)

        columns = ("image", "output")
        self.tree = ttk.Treeview(list_frame, columns=columns, show="headings", selectmode="extended")
        self.tree.heading("image", text="原图")
        self.tree.heading("output", text="输出")
        self.tree.column("image", width=520, anchor="w")
        self.tree.column("output", width=360, anchor="w")
        self.tree.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.tree.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scrollbar.set)

        list_buttons = ttk.Frame(list_frame)
        list_buttons.grid(row=1, column=0, columnspan=2, sticky="ew", padx=10, pady=8)
        ttk.Button(list_buttons, text="移除选中", command=self._remove_selected).pack(side=tk.LEFT)
        ttk.Label(list_buttons, textvariable=self.count_var).pack(side=tk.RIGHT)

        bottom = ttk.Frame(outer)
        bottom.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        bottom.columnconfigure(0, weight=1)

        self.progress = ttk.Progressbar(bottom, mode="determinate")
        self.progress.grid(row=0, column=0, sticky="ew", padx=(0, 10))
        self.start_button = ttk.Button(bottom, text="开始转换", style="Accent.TButton", command=self.start_conversion)
        self.start_button.grid(row=0, column=1)
        ttk.Label(bottom, textvariable=self.status_var).grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 0))

    def _configure_drop(self) -> None:
        if not DND_AVAILABLE:
            return
        for widget in (self.root, self.path_text, self.drop_frame, self.drop_label):
            widget.drop_target_register(DND_FILES)
            widget.dnd_bind("<<Drop>>", self._handle_drop)

    def _append_paths(self, paths: list[Path]) -> None:
        existing = self.path_text.get("1.0", tk.END).strip()
        prefix = "\n" if existing else ""
        text = "\n".join(str(path) for path in paths)
        self.path_text.insert(tk.END, f"{prefix}{text}")
        self.scan_inputs()

    def _handle_drop(self, event) -> None:
        raw_items = self.root.tk.splitlist(event.data)
        self._append_paths([Path(item) for item in raw_items])

    def _select_files(self) -> None:
        filetypes = [("Images", "*.jpg *.jpeg *.png *.tif *.tiff *.bmp"), ("All files", "*.*")]
        paths = filedialog.askopenfilenames(title="选择图片", filetypes=filetypes)
        if paths:
            self._append_paths([Path(path) for path in paths])

    def _select_folder(self) -> None:
        path = filedialog.askdirectory(title="选择文件夹")
        if path:
            self._append_paths([Path(path)])

    def _select_model_file(self) -> None:
        path = filedialog.askopenfilename(
            title="选择 ONNX 模型",
            initialdir=str(DEFAULT_MODEL_DIR),
            filetypes=[("ONNX model", "*.onnx"), ("All files", "*.*")],
        )
        if path:
            self.model_var.set(display_model_path(Path(path)))

    def _refresh_models(self) -> None:
        self.model_paths = discover_models()
        values = [display_model_path(path) for path in self.model_paths]
        self.model_combo.configure(values=values)
        current = resolve_model_path(self.model_var.get())
        if not current.exists() and self.model_paths:
            self.model_var.set(display_model_path(preferred_model(self.model_paths)))
        self.status_var.set(f"已刷新模型列表，找到 {len(self.model_paths)} 个 ONNX 模型")

    def _select_output_dir(self) -> None:
        path = filedialog.askdirectory(title="选择输出目录")
        if path:
            self.output_var.set(path)
            self.scan_inputs()

    def _clear_inputs(self) -> None:
        self.path_text.delete("1.0", tk.END)
        self.jobs = []
        self._refresh_tree()
        self.status_var.set("已清空")

    def _remove_selected(self) -> None:
        selected = set(self.tree.selection())
        if not selected:
            return
        self.jobs = [job for index, job in enumerate(self.jobs) if str(index) not in selected]
        self._refresh_tree()

    def scan_inputs(self) -> None:
        if self.is_running:
            return
        output_dir = Path(self.output_var.get().strip() or DEFAULT_OUTPUT)
        input_paths = split_typed_paths(self.path_text.get("1.0", tk.END))
        jobs, warnings = build_jobs(input_paths, output_dir)
        self.jobs = jobs
        self._refresh_tree()
        if warnings:
            self.status_var.set(f"扫描完成，{len(jobs)} 张图片，{len(warnings)} 条提示")
        else:
            self.status_var.set(f"扫描完成，{len(jobs)} 张图片")

    def _refresh_tree(self) -> None:
        self.tree.delete(*self.tree.get_children())
        for index, job in enumerate(self.jobs):
            self.tree.insert("", tk.END, iid=str(index), values=(str(job.image_path), str(job.output_path)))
        self.count_var.set(f"{len(self.jobs)} 张图片")
        self.progress.configure(value=0, maximum=max(len(self.jobs), 1))

    def start_conversion(self) -> None:
        if self.is_running:
            return
        self.scan_inputs()
        if not self.jobs:
            messagebox.showwarning("没有图片", "请先添加图片或文件夹。")
            return
        output_dir = Path(self.output_var.get().strip() or DEFAULT_OUTPUT)
        output_dir.mkdir(parents=True, exist_ok=True)
        model_path = resolve_model_path(self.model_var.get())
        if not model_path.exists():
            messagebox.showwarning("模型不存在", f"找不到模型文件:\n{model_path}")
            return
        tile_size = int(self.tile_var.get())
        overlap = int(self.overlap_var.get())
        tile_batch_size = int(self.tile_batch_var.get())
        if overlap >= tile_size:
            messagebox.showwarning("参数错误", "Overlap 必须小于 Tile。")
            return
        if tile_batch_size < 1:
            messagebox.showwarning("参数错误", "Batch 必须大于等于 1。")
            return
        if tile_size != 384:
            confirmed = messagebox.askyesno(
                "确认 Tile 参数",
                "当前默认 ONNX 模型支持动态 batch，但输入 tile 尺寸固定为 384×384。\n"
                "如果新模型没有导出为动态尺寸，修改 Tile 可能导致推理失败。\n\n"
                "仍然继续吗？",
            )
            if not confirmed:
                return

        self.is_running = True
        self.start_button.configure(state=tk.DISABLED)
        self.progress.configure(value=0, maximum=len(self.jobs))
        self.status_var.set("正在加载模型")
        thread = threading.Thread(
            target=self._run_worker,
            args=(list(self.jobs), model_path, self.device_var.get(), tile_size, overlap, tile_batch_size),
            daemon=True,
        )
        thread.start()

    def _run_worker(
        self,
        jobs: list[ImageJob],
        model_path: Path,
        device: str,
        tile_size: int,
        overlap: int,
        tile_batch_size: int,
    ) -> None:
        try:
            session = build_session(model_path, device)
            effective_batch_size = resolve_tile_batch_size(session, tile_batch_size)
            self.worker_queue.put(("backend", (device, session.get_providers(), model_path, tile_batch_size, effective_batch_size)))
            for index, job in enumerate(jobs, start=1):
                array = load_rgb(job.image_path)
                restored = infer_array(session, array, tile_size, overlap, tile_batch_size=effective_batch_size)
                save_rgb(restored, job.output_path)
                self.worker_queue.put(("progress", (index, job.image_path, job.output_path)))
            self.worker_queue.put(("done", len(jobs)))
        except Exception as exc:
            self.worker_queue.put(("error", str(exc)))

    def _poll_worker(self) -> None:
        try:
            while True:
                event, payload = self.worker_queue.get_nowait()
                if event == "progress":
                    index, image_path, output_path = payload
                    self.progress.configure(value=index)
                    self.status_var.set(f"{index}/{len(self.jobs)}  {image_path.name} -> {output_path.name}")
                elif event == "backend":
                    requested_device, providers, model_path, requested_batch_size, effective_batch_size = payload
                    provider_text = ", ".join(providers)
                    self.status_var.set(
                        f"模型 {model_path.name} 已加载；后端: {provider_text}；Tile batch: {effective_batch_size}"
                    )
                    if effective_batch_size != requested_batch_size:
                        messagebox.showwarning(
                            "Batch 已回退",
                            "当前 ONNX 模型是固定 batch 输入，已经自动回退为 Batch=1。\n"
                            "要启用 tile batch，请选择 quality_15ms_best_batched.onnx。",
                        )
                    if requested_device == "gpu" and "CUDAExecutionProvider" not in providers:
                        messagebox.showwarning(
                            "GPU 未启用",
                            "当前环境没有可用的 CUDAExecutionProvider，已经使用 CPU 推理。\n"
                            "要使用 GPU，请安装 onnxruntime-gpu，并确保显卡、CUDA/cuDNN 环境匹配。",
                        )
                elif event == "done":
                    self.is_running = False
                    self.start_button.configure(state=tk.NORMAL)
                    self.status_var.set(f"完成，已转换 {payload} 张图片")
                    messagebox.showinfo("完成", f"已转换 {payload} 张图片。")
                elif event == "error":
                    self.is_running = False
                    self.start_button.configure(state=tk.NORMAL)
                    self.status_var.set("转换失败")
                    messagebox.showerror("转换失败", str(payload))
        except queue.Empty:
            pass
        self.root.after(100, self._poll_worker)


def main() -> None:
    if DND_AVAILABLE and TkinterDnD is not None:
        root = TkinterDnD.Tk()
    else:
        root = tk.Tk()
    SISRGui(root)
    root.mainloop()


if __name__ == "__main__":
    main()
