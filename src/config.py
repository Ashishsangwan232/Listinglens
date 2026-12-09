"""All settings in one place. Every field can be overridden from the command line:
    python src/train.py --run_name resnet_bert --image_backbone resnet50 --text_backbone bert-base-uncased
"""
import argparse
from dataclasses import dataclass, field, asdict
from pathlib import Path

KAGGLE_CANDIDATES = [
    Path("/kaggle/input/datasets/paramaggarwal/fashion-product-images-small"),
    Path("/kaggle/input/fashion-product-images-small"),
    Path("data/fashion-dataset"),
]


def find_data_dir() -> Path:
    for base in KAGGLE_CANDIDATES:
        for p in (base, base / "myntradataset"):
            if (p / "styles.csv").exists() and (p / "images").is_dir():
                return p
    return KAGGLE_CANDIDATES[-1]


@dataclass
class Config:
    # paths
    data_dir: str = ""                      # empty = auto-detect
    out_dir: str = "runs"
    run_name: str = "fusion_effb0_distilbert"
    # model
    image_backbone: str = "efficientnet_b0"  # efficientnet_b0 | resnet50 | mobilenet_v3_small
    text_backbone: str = "distilbert-base-uncased"  # any HF encoder, e.g. bert-base-uncased
    text_from_config: bool = False          # internal: build text encoder from saved config (inference)
    fusion: str = "full"                    # full = [i, t, i*t, |i-t|] ; concat = [i, t]
    proj_dim: int = 256
    pretrained: bool = True                 # ImageNet weights for the CNN
    freeze_backbones: bool = False          # ablation: train only the heads
    # data
    img_size: int = 224
    max_len: int = 32
    min_class_count: int = 50
    neg_per_pos: int = 1
    neg_mix: dict = field(default_factory=lambda: {"category": 0.5, "colour": 0.3, "gender": 0.2})
    attrs: tuple = ("articleType", "baseColour", "gender")
    limit: int = 0                          # >0: use a random subset of products (quick experiments)
    # training
    batch_size: int = 64
    epochs: int = 8
    lr_text: float = 2e-5
    lr_image: float = 1e-4
    lr_head: float = 1e-3
    weight_decay: float = 0.01
    warmup_frac: float = 0.05
    patience: int = 2                       # early stopping on val PR-AUC
    attr_loss_weight: float = 0.5
    label_smoothing: float = 0.05
    grad_clip: float = 1.0
    amp: bool = True
    num_workers: int = 4
    seed: int = 42

    @property
    def data_path(self) -> Path:
        return Path(self.data_dir) if self.data_dir else find_data_dir()

    @property
    def run_dir(self) -> Path:
        return Path(self.out_dir) / self.run_name

    def to_dict(self):
        d = asdict(self)
        d["attrs"] = list(self.attrs)
        return d

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        if "attrs" in d:
            d["attrs"] = tuple(d["attrs"])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def _bool(s):
    return str(s).lower() in ("1", "true", "yes", "y")


def get_config(argv=None) -> Config:
    cfg = Config()
    ap = argparse.ArgumentParser()
    for k, v in asdict(cfg).items():
        if isinstance(v, (dict, tuple, list)):
            continue
        ap.add_argument(f"--{k}", type=_bool if isinstance(v, bool) else type(v), default=v)
    for k, v in vars(ap.parse_args(argv)).items():
        setattr(cfg, k, v)
    return cfg
