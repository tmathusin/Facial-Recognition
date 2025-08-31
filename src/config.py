from dataclasses import dataclass

@dataclass
class Config:
    data_dir: str = "data/att_faces"
    img_height: int = 112
    img_width: int = 92
    color_mode: str = "grayscale"  # "grayscale" or "rgb"
    batch_size: int = 32
    val_split: float = 0.15
    test_split: float = 0.15
    seed: int = 42
    augment: bool = True
    arch: str = "cnn"  # "cnn" or "mobilenetv2"
    learning_rate: float = 1e-3
    epochs: int = 50
    model_dir: str = "models"
    report_dir: str = "reports"
    model_name: str = "cnn_orl"