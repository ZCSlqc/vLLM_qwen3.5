import os
import logging
from dotenv import load_dotenv
from modelscope.hub.snapshot_download import snapshot_download
from huggingface_hub import snapshot_download as hf_snapshot_download
from datasets import load_dataset
from modelscope.msdatasets import MsDataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

class ModelDownloader:
    """
    万能模型下载工具
    支持：ModelScope / HF 国内镜像 / HF 官方
    """
    def __init__(self, hf_token: str = ""):
        self.hf_token = hf_token or None

    def _token(self):
        """返回 token（None 表示不需要）"""
        return self.hf_token or None

    def download_from_modelscope(self, model_id: str, save_dir: str) -> str:
        """从 ModelScope 下载（国内高速）"""
        log.info("开始下载 ModelScope 模型: %s", model_id)
        model_dir = snapshot_download(
            model_id=model_id,
            cache_dir=save_dir,
            revision="master",
            max_workers=8,
        )
        log.info("ModelScope 下载完成: %s", model_dir)
        return model_dir

    def download_from_hf_mirror(self, model_id: str, save_dir: str) -> str:
        """从 HF 国内镜像下载（推荐）"""
        # 使用 session 传递 token，避免污染全局 os.environ
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        log.info("开始下载 HF-Mirror 模型: %s", model_id)
        hf_snapshot_download(
            repo_id=model_id,
            local_dir=save_dir,
            token=self._token(),
            resume_download=True,
            max_workers=8,
        )
        log.info("HF-Mirror 下载完成: %s", save_dir)
        return save_dir

    def download_from_hf_official(self, model_id: str, save_dir: str) -> str:
        """从官方 HuggingFace 下载"""
        log.info("开始下载 HF-Official 模型: %s", model_id)
        hf_snapshot_download(
            repo_id=model_id,
            local_dir=save_dir,
            token=self._token(),
            resume_download=True,
            max_workers=4,
        )
        log.info("HF-Official 下载完成: %s", save_dir)
        return save_dir

    def download(self, method: str, model_id: str, save_dir: str) -> str:
        """统一下载入口"""
        os.makedirs(save_dir, exist_ok=True)

        dispatch = {
            "modelscope": self.download_from_modelscope,
            "hf_mirror": self.download_from_hf_mirror,
            "hf_official": self.download_from_hf_official,
        }
        fn = dispatch.get(method)
        if fn is None:
            raise ValueError("方法必须是：modelscope / hf_mirror / hf_official")
        return fn(model_id, save_dir)

class DatasetDownloader:
    """
    万能数据集下载工具（通用版）
    支持：HF 国内镜像 / HF 官方 / ModelScope
    """
    def __init__(self, hf_token: str = ""):
        self.hf_token = hf_token or None

    def _token(self):
        """返回 token（None 表示不需要）"""
        return self.hf_token or None

    def download_from_hf_mirror(self, dataset_id: str, save_dir: str):
        """HF 国内镜像下载数据集（推荐，下载你要的那两个）"""
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        log.info("开始下载 HF-Mirror 数据集: %s", dataset_id)
        ds = load_dataset(
            dataset_id,
            cache_dir=save_dir,
            download_mode="reuse_cache_if_exists",
            token=self._token(),
        )
        log.info("HF-Mirror 数据集下载完成: %s", save_dir)
        return ds

    def download_from_hf_official(self, dataset_id: str, save_dir: str):
        """HF 官方下载数据集"""
        log.info("开始下载 HF-Official 数据集: %s", dataset_id)
        ds = load_dataset(
            dataset_id,
            cache_dir=save_dir,
            token=self._token(),
        )
        log.info("HF-Official 数据集下载完成: %s", save_dir)
        return ds

    def download_from_modelscope(self, dataset_id: str, save_dir: str):
        """ModelScope 下载数据集"""
        log.info("开始下载 ModelScope 数据集: %s", dataset_id)
        ds = MsDataset.load(
            dataset_id,
            cache_dir=save_dir,
        )
        log.info("ModelScope 数据集下载完成: %s", save_dir)
        return ds

    def download(self, method: str, dataset_id: str, save_dir: str):
        """统一入口（和 ModelDownloader 一模一样）"""
        os.makedirs(save_dir, exist_ok=True)

        dispatch = {
            "hf_mirror": self.download_from_hf_mirror,
            "hf_official": self.download_from_hf_official,
            "modelscope": self.download_from_modelscope,
        }
        fn = dispatch.get(method)
        if fn is None:
            raise ValueError("方法必须是：modelscope / hf_mirror / hf_official")
        return fn(dataset_id, save_dir)
    
# ==================== MAIN 入口 ====================
if __name__ == "__main__":
    # 配置 — 优先读 .env，fallback 用下方默认值
    load_dotenv()
    HF_TOKEN = os.getenv("HF_TOKEN", "")
    DOWNLOAD_METHOD = os.getenv("DOWNLOAD_METHOD", "modelscope")  # 选一个：hf_mirror / hf_official / modelscope
    MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen3.6-27B")
    SAVE_DIR = os.getenv("SAVE_DIR", f"/data/openclaw/{MODEL_ID}")

    # "Qwen/Qwen2.5-14B-Instruct-GPTQ-Int4"     modelscope
    # "Qwen/Qwen3.5-2B-BASE"                    modelscope
    # "Qwen/Qwen3.5-4B"                         modelscope
    # "Qwen/Qwen3.5-9B"                         modelscope
    # "Qwen/Qwen3.5-27b-GPTQ-Int4"              modelscope
    # "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4"          modelscope
    # "tclf90/Qwen3.5-9B-AWQ"                   modelscope
    # "DavidWen2025/Qwen3.5-9B-GPTQ-4bit"       modelscope
    # "facebook/dinov2-large"                   modelscope
    # "iic/SenseVoiceSmall"                     modelscope
    # "stabilityai/stable-point-aware-3d"       hf_mirror
    # "google-bert/bert-large-uncased"          hf_mirror
    # "sentence-transformers/all-MiniLM-L6-v2"  hf_mirror

    try:
        downloader = ModelDownloader(hf_token=HF_TOKEN)
        downloader.download(
            method=DOWNLOAD_METHOD,
            model_id=MODEL_ID,
            save_dir=SAVE_DIR,
        )
    except Exception:
        log.exception("模型下载失败")
        raise

    DATASET_DOWNLOAD_METHOD = os.getenv("DATASET_DOWNLOAD_METHOD", "hf_mirror")
    DATASET_ID = os.getenv("DATASET_ID", "mlabonne/FineTome-100k")
    DATASET_SAVE_DIR = os.getenv("DATASET_SAVE_DIR", f"/data/openclaw/dataset/{DATASET_ID}")
    # "evalscope/Qwen3-VL-Test-Collection"      modelscope
    # "unsloth/OpenMathReasoning-mini"          hf_mirror

    # 执行数据集下载（需要就打开注释）
    # try:
    #     dataset_downloader = DatasetDownloader(hf_token=HF_TOKEN)
    #     dataset_downloader.download(
    #         method=DATASET_DOWNLOAD_METHOD,
    #         dataset_id=DATASET_ID,
    #         save_dir=DATASET_SAVE_DIR,
    #     )
    # except Exception:
    #     log.exception("数据集下载失败")
    #     raise
