from dataclasses import dataclass, field
from typing import List, Dict

@dataclass
class Paths:
    datasets_root: str = r"F:/Tesis/Practica v2/Dataset"
    #datasets_root: str = r"C:/Users/Eugenio/Desktop/project/Practica/Dataset"
    train_dir: str = datasets_root + "/TRAIN-DT"
    test_dir:  str = datasets_root + "/TEST-DT"

    semeval_train_dir: str = train_dir + "/SemEval"
    semeval_test_dir:  str = test_dir  + "/SemEval"

    tass_train_dir: str = train_dir + "/Tass"
    tass_test_dir:  str = test_dir  + "/Tass"

    runs_dir: str = "runs"


@dataclass
class Training:
    # Hiperparámetros de entrenamiento
    max_len: int = 256
    batch_size: int = 16
    lr: float = 2e-5
    warmup_ratio: float = 0.10
    epochs: int = 6
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    dropout: float = 0.10
    seed: int = 42
    # Estrategias de Trainer
    eval_strategy: str = "epoch"
    save_strategy: str = "epoch"
    logging_steps: int = 50
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "f1_macro"

@dataclass
class Labels:
    # Etiquetas del problema (índice = id de clase)
    label_list: List[str] = field(default_factory=lambda: ["positivo", "negativo", "neutro", "ninguno"])
    # División de datos
    split: Dict[str, float] = field(default_factory=lambda: dict(train=0.70, val=0.15, test=0.15))

@dataclass
class Models:
    # Modelo principal (BETO)
    model_name: str = "dccuchile/bert-base-spanish-wwm-uncased"
    # Modelos para ablation / comparación
    ablations: List[str] = field(default_factory=lambda: [
        "dccuchile/bert-base-spanish-wwm-cased",
        "bert-base-multilingual-cased",
    ])

@dataclass
class Compute:
    fp16: bool = False            # GPU NVIDIA con soporte
    gradient_checkpointing: bool = False
    grad_accum_steps: int = 1

@dataclass
class Config:
    paths: Paths = Paths()
    train: Training = Training()
    labels: Labels = Labels()
    models: Models = Models()
    compute: Compute = Compute()

# Instancia global conv

# Instancia global de configuración (para usarla en todo el proyecto)
cfg = Config()
