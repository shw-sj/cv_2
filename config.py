"""全局配置：路径、SIFT 参数、词典与编码参数。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent      # 本项目所有路径都相对这里

IMAGES_DIR = ROOT / "oxbuild_images"
GT_DIR = ROOT / "gt_files_170407"

DATA_DIR = ROOT / "data"
INDEX_DIR = DATA_DIR / "index"          # images.csv / queries.csv / gt.json
FEATURE_DIR = DATA_DIR / "features"     # 每图一个 npz
VOCAB_DIR = DATA_DIR / "vocab"          # K-均值中心
BOW_DIR = DATA_DIR / "bow"              # BoW 矩阵
RESULTS_DIR = ROOT / "results"
DOCS_DIR = ROOT / "docs"

IMAGES_CSV = INDEX_DIR / "images.csv"
QUERIES_CSV = INDEX_DIR / "queries.csv"
GT_JSON = INDEX_DIR / "gt.json"
STATS_JSON = INDEX_DIR / "dataset_stats.json"

# 11 个有查询的建筑（每类 5 个查询），其余 6 类只作干扰
QUERY_BUILDINGS = ["all_souls", "ashmolean", "balliol", "bodleian", "christ_church",
                   "cornmarket", "hertford", "keble", "magdalen", "pitt_rivers",
                   "radcliffe_camera"]
DISTRACTOR_BUILDINGS = ["jesus", "new", "oriel", "oxford", "trinity", "worcester"]
ALL_BUILDINGS = sorted(QUERY_BUILDINGS + DISTRACTOR_BUILDINGS, key=len, reverse=True)

# SIFT：nfeatures=1500 把描述子总量压到约 7M，mAP 基本不掉
SIFT_PARAMS = dict(nfeatures=1500, nOctaveLayers=3,    # 每个 octave 3 层 DoG
                   contrastThreshold=0.04,             # 低对比度极值阈值
                   edgeThreshold=10,                   # 边缘响应阈值
                   sigma=1.6)                          # 输入图已按 σ=1.6 模糊

ROOT_SIFT = True      # 编码时施加 rootSIFT；npz 里存原始描述子
MAX_SIDE = None       # 读图时长边上限，None = 不缩放

VOCAB_SIZE_DEFAULT = 1024
VOCAB_SIZES = (256, 1024, 4096, 8192)
VOCAB_TRAIN_IMAGES = 2500         # 抽样图像数（已排除 55 张查询图）
VOCAB_SAMPLE_PER_IMAGE = 100      # 每图采样描述子数，合计约 25 万
VOCAB_KMEANS_ITERS = 25
VOCAB_KMEANS_TOL = 1e-4
VOCAB_SEED = 2024

BOW_POWER = 0.5       # tf 的幂律归一化
BOW_L2 = True         # 末尾 L2 归一化，内积即余弦相似度
QUERY_MODE_DEFAULT = "roi"   # roi = 按 gt 裁查询区域；full = 整张查询图
NUM_WORKERS = 12


def building_of(image_id):
    """由 image_id 取建筑名；按 `_` 切分会截断，故用最长前缀匹配。"""
    for b in ALL_BUILDINGS:
        if image_id.startswith(b + "_"):
            return b
    return "unknown"


def feature_dir():
    return FEATURE_DIR / "sift"


def _suffix(root_sift):
    """关闭 rootSIFT 的配置加 `_raw`，避免覆盖默认产物。"""
    return "" if root_sift else "_raw"


def vocab_path(k, root_sift=True):
    return VOCAB_DIR / f"sift_k{k}{_suffix(root_sift)}.npz"


def bow_path(k, power=BOW_POWER, root_sift=True):
    return BOW_DIR / f"sift_k{k}_p{power:g}{_suffix(root_sift)}.npz"


def ensure_dirs():
    for d in (INDEX_DIR, FEATURE_DIR, VOCAB_DIR, BOW_DIR, RESULTS_DIR, DOCS_DIR):
        d.mkdir(parents=True, exist_ok=True)
