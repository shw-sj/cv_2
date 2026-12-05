"""启动 Oxford5k 桌面检索。"""

import argparse
import sys
import tkinter as tk
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, SimpleQueue
from statistics import mean
from threading import Event
from tkinter import messagebox, ttk

from PIL import Image, ImageTk

# 编辑器直接运行此文件时，Python 的模块搜索路径从 ui/ 开始。
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import PATHS
from core.oxford import OxfordQuery, load_queries
from core.utils import RetrievalError, get_logger
from ui.retrieval import RetrievalSession

log = get_logger("ui")
PAGE = "#f4f6f0"
PAPER = "#fffefa"
INK = "#192821"
MUTED = "#52635a"
GREEN = "#176345"
SOFT = "#e8f1e5"
LINE = "#dce7db"
LIME = "#d2fa94"
FONT = "Microsoft YaHei UI"
MONO = "Consolas"
GALLERY_COLUMNS = 5
GALLERY_LIMIT = 10
THUMBNAIL_SIZE = (106, 148)
LANDMARKS = {
    "all_souls": "All Souls College",
    "ashmolean": "Ashmolean Museum",
    "balliol": "Balliol College",
    "bodleian": "Bodleian Library",
    "christ_church": "Christ Church",
    "cornmarket": "Cornmarket Street",
    "hertford": "Hertford College",
    "keble": "Keble College",
    "magdalen": "Magdalen College",
    "pitt_rivers": "Pitt Rivers Museum",
    "radcliffe_camera": "Radcliffe Camera",
}


def surface(parent, color=PAPER, border=0):
    return tk.Frame(parent, bg=color, highlightthickness=border, highlightbackground=LINE)


def label(parent, text="", size=10, color=INK, bold=False, bg=PAPER, anchor="w", **options):
    return tk.Label(
        parent, text=text, fg=color, bg=bg, anchor=anchor,
        font=(FONT, size, "bold" if bold else "normal"), **options,
    )


def button(parent, text, command, primary=False):
    return tk.Button(
        parent, text=text, command=command, font=(FONT, 10, "bold"),
        bg=GREEN if primary else SOFT, fg="white" if primary else GREEN,
        activebackground="#104e36" if primary else "#dcebd8",
        activeforeground="white" if primary else INK,
        disabledforeground="#7e9083", relief="flat", borderwidth=0,
        cursor="hand2", padx=11, pady=6,
    )


def read_image(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def fitted(image, width, height):
    preview = image.copy()
    preview.thumbnail((width, height), Image.Resampling.LANCZOS)
    return preview


def photo_preview(path, size, master):
    with Image.open(path) as image:
        image.thumbnail(size, Image.Resampling.LANCZOS)
        return ImageTk.PhotoImage(image, master=master)


def format_box(box):
    return "  ".join(f"{name} {value:g}" for name, value in zip(("x₁", "y₁", "x₂", "y₂"), box))


class RetrievalWindow:
    def __init__(self, root: tk.Tk, queries: list[OxfordQuery], session: RetrievalSession):
        self.root = root
        self.session = session
        self.queries = queries
        self.by_landmark = defaultdict(list)
        for query in queries:
            self.by_landmark[query.landmark].append(query)
        self.landmark_keys = sorted(self.by_landmark)
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.stop = Event()
        self.query_image = None
        self.mock = False
        self.ranking: list[dict] = []

        root.title("对象图像检索 · Oxford Buildings")
        root.geometry("1240x820")
        root.minsize(1050, 765)
        root.configure(bg=PAGE)
        root.protocol("WM_DELETE_WINDOW", self.close)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TCombobox", padding=4, foreground=INK, fieldbackground=PAPER)
        style.map("TCombobox", fieldbackground=[("readonly", PAPER)], foreground=[("readonly", INK)])
        style.configure("Results.TNotebook", background=PAGE, borderwidth=0)
        style.configure("Results.TNotebook.Tab", font=(FONT, 10), padding=(12, 5))
        style.map("Results.TNotebook.Tab",
                  background=[("selected", PAPER), ("!selected", SOFT)],
                  foreground=[("selected", GREEN), ("!selected", INK)])
        root.option_add("*TCombobox*Listbox.font", (FONT, 10))

        self.build_window()
        default_landmark = "radcliffe_camera"
        index = self.landmark_keys.index(default_landmark) if default_landmark in self.by_landmark else 0
        self.landmark_picker.current(index)
        self.pick_landmark()

    def close(self):
        self.stop.set()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()

    def build_window(self):
        header = surface(self.root)
        header.pack(fill="x")
        label(header, "视觉检索", size=15, bold=True).pack(side="left", padx=(22, 13), pady=12)
        label(header, "OXFORD BUILDINGS", color=GREEN, bold=True).pack(side="left")

        main = surface(self.root, PAGE)
        main.pack(fill="both", expand=True, padx=22, pady=(14, 0))
        intro = surface(main, SOFT, 1)
        intro.pack(fill="x", pady=(0, 13))
        intro_text = surface(intro, SOFT)
        intro_text.pack(side="left", padx=20, pady=12)
        label(intro_text, "对象图像检索", size=23, bold=True, bg=SOFT).pack(anchor="w")
        label(intro_text, "选择官方查询图，使用标注选区检索图库。", color=MUTED, bg=SOFT).pack(anchor="w", pady=(3, 0))
        summary = f"{len(self.landmark_keys)} 个地标  /  {len(self.queries)} 个官方查询"
        label(intro, summary, color=GREEN, bold=True, bg=SOFT).pack(side="right", padx=20)
        self.source_value = label(intro, "数据源待确认", color=MUTED, bg=SOFT)
        self.source_value.pack(side="right")

        workspace = surface(main, PAGE)
        workspace.pack(fill="both", expand=True)
        workspace.columnconfigure(0, minsize=320)
        workspace.columnconfigure(1, weight=1)
        workspace.rowconfigure(0, weight=1)
        query_panel = surface(workspace, border=1)
        query_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        results_panel = surface(workspace, border=1)
        results_panel.grid(row=0, column=1, sticky="nsew")
        self.build_query_panel(query_panel)
        self.build_results_panel(results_panel)
        self.status = label(main, "请选择查询图并开始检索。", size=9, color=MUTED,
                            bg=PAGE, wraplength=990, justify="left")
        self.status.pack(fill="x", pady=7)

    def build_query_panel(self, panel):
        inner = surface(panel)
        inner.pack(fill="both", expand=True, padx=13, pady=13)
        label(inner, "查询图片", size=15, bold=True).pack(fill="x", pady=(0, 7))

        label(inner, "地标", color=MUTED).pack(fill="x")
        self.landmark_picker = ttk.Combobox(
            inner, values=[LANDMARKS.get(key, key) for key in self.landmark_keys],
            height=len(self.landmark_keys),
            state="readonly", font=(FONT, 10),
        )
        self.landmark_picker.pack(fill="x", pady=(2, 5))
        self.landmark_picker.bind("<<ComboboxSelected>>", self.pick_landmark)
        label(inner, "官方查询", color=MUTED).pack(fill="x")
        self.query_picker = ttk.Combobox(inner, state="readonly", font=(FONT, 10), width=28)
        self.query_picker.pack(fill="x", pady=(2, 8))
        self.query_picker.bind("<<ComboboxSelected>>", self.pick_query)

        self.canvas = tk.Canvas(inner, width=288, height=218, bg=SOFT, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.draw_query)
        self.file_info = label(inner, size=9, color=MUTED, wraplength=286, justify="left")
        self.file_info.pack(fill="x", pady=(5, 7))

        label(inner, "官方框坐标", bold=True).pack(fill="x")
        self.box_info = tk.Label(inner, bg=SOFT, fg=GREEN, anchor="w", padx=7, pady=5, font=(MONO, 9))
        self.box_info.pack(fill="x", pady=(4, 8))
        self.search_button = button(inner, "开始检索", self.search, primary=True)
        self.search_button.pack(fill="x")

    def build_results_panel(self, panel):
        inner = surface(panel)
        inner.pack(fill="both", expand=True, padx=15, pady=13)
        heading = surface(inner)
        heading.pack(fill="x", pady=(0, 10))
        label(heading, "匹配结果", size=15, bold=True).pack(side="left")
        self.map_button = button(heading, "计算 mAP", self.evaluate_all)
        self.map_button.pack(side="right")
        self.map_value = label(heading, "mAP  —", color=GREEN, bold=True, bg=SOFT, padx=11, pady=6)
        self.map_value.pack(side="right", padx=(0, 8))
        self.ap_value = label(heading, "AP  —", color=GREEN, bold=True, bg=SOFT, padx=11, pady=6)
        self.ap_value.pack(side="right", padx=(0, 8))

        result_area = surface(inner, PAGE, 1)
        result_area.pack(fill="both", expand=True)
        self.empty_results = label(result_area, "暂无匹配结果", color=MUTED, bg=PAGE, anchor="center")

        self.result_views = ttk.Notebook(result_area, style="Results.TNotebook")
        self.gallery_panel = surface(self.result_views, PAGE)
        self.ranking_panel = surface(self.result_views)
        self.result_views.add(self.gallery_panel, text=f"前 {GALLERY_LIMIT} 张")
        self.result_views.add(self.ranking_panel, text="完整排名")
        self.build_gallery(self.gallery_panel)

        columns = ("rank", "filename", "bow", "inliers")
        self.ranking_view = ttk.Treeview(self.ranking_panel, columns=columns, show="headings")
        for column, title, width in zip(columns, ("名次", "图片文件名", "词袋分", "重排内点"), (64, 240, 92, 92)):
            self.ranking_view.heading(column, text=title)
            self.ranking_view.column(column, width=width, stretch=column == "filename",
                                     anchor="w" if column == "filename" else "center")
        scroll = ttk.Scrollbar(self.ranking_panel, orient="vertical", command=self.ranking_view.yview)
        self.ranking_view.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.ranking_view.pack(side="left", fill="both", expand=True)
        self.ranking_view.bind("<Double-1>", self.open_selected_match)
        self.ranking_view.bind("<Return>", self.open_selected_match)

    def build_gallery(self, panel):
        self.gallery_cards = surface(panel, PAGE)
        self.gallery_cards.pack(fill="both", expand=True, padx=5, pady=5)
        for column in range(GALLERY_COLUMNS):
            self.gallery_cards.columnconfigure(column, weight=1, uniform="card")
        for row in range(GALLERY_LIMIT // GALLERY_COLUMNS):
            self.gallery_cards.rowconfigure(row, weight=1, uniform="card")

    def clear_gallery(self):
        for card in self.gallery_cards.winfo_children():
            card.destroy()

    def render_gallery(self):
        self.clear_gallery()
        for rank, entry in enumerate(self.ranking[:GALLERY_LIMIT], start=1):
            path = self.session.result_path(entry["img_id"])
            text = f"第 {rank} 名"
            try:
                thumbnail = photo_preview(path, THUMBNAIL_SIZE, self.root)
            except OSError:
                thumbnail = None
                text += "\n图片不可用"
            card = tk.Button(
                self.gallery_cards, image=thumbnail, text=text, compound="top",
                bg=PAPER, fg=INK, activebackground=SOFT, activeforeground=GREEN,
                disabledforeground=MUTED, font=(FONT, 9), relief="flat", borderwidth=0,
                highlightthickness=1, highlightbackground=LINE, padx=4, pady=4,
                cursor="hand2" if thumbnail else "arrow", state="normal" if thumbnail else "disabled",
                command=lambda position=rank: self.open_match(position),
            )
            card.thumbnail = thumbnail
            row, column = divmod(rank - 1, GALLERY_COLUMNS)
            card.grid(row=row, column=column, sticky="nsew", padx=4, pady=4)

    def open_selected_match(self, _event=None):
        selection = self.ranking_view.selection()
        if selection and not self.mock:
            self.open_match(int(selection[0]))

    def open_match(self, rank: int):
        entry = self.ranking[rank - 1]
        path = self.session.result_path(entry["img_id"])
        size = (min(960, self.root.winfo_screenwidth() - 100),
                min(680, self.root.winfo_screenheight() - 140))
        try:
            photo = photo_preview(path, size, self.root)
        except OSError:
            messagebox.showerror("图片不可用", f"无法打开 {path.name}。", parent=self.root)
            return

        preview = tk.Toplevel(self.root, bg=PAPER)
        preview.transient(self.root)
        preview.title(f"第 {rank} 名 · {path.name}")
        preview.bind("<Escape>", lambda _event: preview.destroy())
        image = label(preview, image=photo, anchor="center")
        image.photo = photo
        image.pack(fill="both", expand=True, padx=12, pady=12)
        inliers = entry["inliers"] or "—"
        details = f"{path.name}   ·   词袋分 {entry['bow']:.4f}   ·   重排内点 {inliers}"
        label(preview, details, color=MUTED, anchor="center").pack(fill="x", padx=12, pady=(0, 12))
        preview.focus_set()

    def pick_landmark(self, _event=None):
        landmark = self.landmark_keys[self.landmark_picker.current()]
        self.query_list = self.by_landmark[landmark]
        values = [f"{q.query_id.rsplit('_', 1)[-1]} · {q.image_id}.jpg" for q in self.query_list]
        self.query_picker.configure(values=values)
        self.query_picker.current(0)
        self.pick_query()

    def pick_query(self, _event=None):
        self.query = self.query_list[self.query_picker.current()]
        path = self.session.image_path(self.query)
        self.ap_value.configure(text="AP  —")
        self.ranking = []
        self.clear_gallery()
        self.ranking_view.delete(*self.ranking_view.get_children())
        self.result_views.pack_forget()
        self.empty_results.pack(fill="both", expand=True)
        self.box_info.configure(text=format_box(self.query.roi))
        try:
            self.query_image = read_image(path)
        except OSError as exc:
            self.query_image = None
            self.canvas.delete("all")
            self.file_info.configure(text=path.name)
            self.status.configure(text=f"无法打开查询图：{exc}")
        else:
            image = self.query_image
            self.file_info.configure(text=f"{path.name}   ·   {image.width} × {image.height}")
            self.status.configure(text="查询坐标以原图像素为单位。")
            self.draw_query()
        self.set_busy(False)

    def set_busy(self, busy: bool):
        picker_state = "disabled" if busy else "readonly"
        self.landmark_picker.configure(state=picker_state)
        self.query_picker.configure(state=picker_state)
        self.search_button.configure(state="disabled" if busy or self.query_image is None else "normal")
        self.map_button.configure(state="disabled" if busy or self.mock else "normal")

    def search(self):
        self.set_busy(True)
        self.status.configure(text=f"正在检索 {self.query.query_id}…")
        self.poll_job(self.executor.submit(self.session.search, self.query), self.show_results)

    def evaluate_all(self):
        self.set_busy(True)
        progress = SimpleQueue()
        self.status.configure(text="正在评估官方查询…")
        self.map_value.configure(text=f"mAP  评估中 0/{len(self.queries)}")
        self.poll_job(self.executor.submit(self.evaluate_queries, progress), self.show_map, progress)

    def evaluate_queries(self, progress):
        if self.session.retriever.data_source != "real":
            return None
        scores = []
        for query in self.queries:
            if self.stop.is_set():
                return None
            scores.append(self.session.search(query)["ap"])
            progress.put(len(scores))
        return mean(scores)

    def poll_job(self, future, display, progress=None):
        if progress is not None:
            try:
                while True:
                    completed = progress.get_nowait()
                    self.map_value.configure(text=f"mAP  评估中 {completed}/{len(self.queries)}")
            except Empty:
                pass
        if not future.done():
            self.root.after(50, self.poll_job, future, display, progress)
            return
        try:
            display(future.result())
        except (RetrievalError, OSError, ValueError) as exc:
            self.status.configure(text=f"操作失败：{exc}")
            if progress is not None:
                self.map_value.configure(text="mAP  —")
        except Exception:
            log.exception("界面后台任务失败")
            self.status.configure(text="操作失败，请查看终端日志。")
            if progress is not None:
                self.map_value.configure(text="mAP  —")
        finally:
            self.set_busy(False)

    def show_map(self, score):
        if score is None:
            self.mock = True
            self.source_value.configure(text="演示数据（mock）")
            self.map_value.configure(text="mAP  —")
            self.status.configure(text="演示数据不计算 mAP。")
            return
        self.map_value.configure(text=f"mAP  {score:.4f}")
        self.source_value.configure(text="真实图库")
        self.status.configure(text=f"已评估 {len(self.queries)} 个查询。")

    def show_results(self, result: dict):
        self.ranking = result["results"]
        score = result["ap"]
        self.mock = result["data_source"] == "mock"
        source = "演示数据（mock）" if self.mock else "真实图库"
        self.source_value.configure(text=source)
        self.status.configure(text=f"{len(self.ranking)} 条结果   ·   {result['time_ms']} ms")
        self.ap_value.configure(text="AP  —" if score is None else f"AP  {score:.4f}")
        self.ranking_view.delete(*self.ranking_view.get_children())
        for rank, entry in enumerate(self.ranking, start=1):
            values = (rank, f"{entry['img_id']}.jpg", f"{entry['bow']:.4f}", entry["inliers"] or "—")
            self.ranking_view.insert("", "end", iid=str(rank), values=values)
        if self.ranking:
            self.result_views.tab(self.gallery_panel, state="disabled" if self.mock else "normal")
            self.result_views.select(self.ranking_panel if self.mock else self.gallery_panel)
            if self.mock:
                self.clear_gallery()
            else:
                self.render_gallery()
            self.ranking_view.yview_moveto(0)
            self.empty_results.pack_forget()
            self.result_views.pack(fill="both", expand=True)
        else:
            self.clear_gallery()
            self.result_views.pack_forget()
            self.empty_results.pack(fill="both", expand=True)

    def draw_query(self, _event=None):
        if self.query_image is None:
            return
        width = max(self.canvas.winfo_width(), self.canvas.winfo_reqwidth())
        height = max(self.canvas.winfo_height(), self.canvas.winfo_reqheight())
        preview = fitted(self.query_image, width - 12, height - 12)
        self.query_photo = ImageTk.PhotoImage(preview, master=self.root)
        image_left = (width - preview.width) // 2
        image_top = (height - preview.height) // 2
        scale_x = preview.width / self.query_image.width
        scale_y = preview.height / self.query_image.height
        x1, y1, x2, y2 = self.query.roi
        points = (image_left + x1 * scale_x, image_top + y1 * scale_y,
                  image_left + x2 * scale_x, image_top + y2 * scale_y)
        self.canvas.delete("all")
        self.canvas.create_image(image_left, image_top, image=self.query_photo, anchor="nw")
        self.canvas.create_rectangle(*points, outline=GREEN, width=4)
        self.canvas.create_rectangle(*points, outline=LIME, width=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=PATHS["oxford_images"],
                        help="Oxford5k JPG 目录")
    parser.add_argument("--gt", type=Path, default=PATHS["oxford_gt"],
                        help="Oxford5k 官方标注目录")
    args = parser.parse_args()

    try:
        queries = load_queries(args.gt)
        session = RetrievalSession(args.images)
        missing = [query for query in queries if not session.image_path(query).is_file()]
        if missing:
            path = session.image_path(missing[0])
            raise FileNotFoundError(f"缺少 {len(missing)} 张查询图，例如 {path}。请检查 --images。")
        root = tk.Tk()
    except (OSError, ValueError, tk.TclError) as exc:
        parser.exit(2, f"启动失败：{exc}\n")

    RetrievalWindow(root, queries, session)
    root.mainloop()


if __name__ == "__main__":
    main()
