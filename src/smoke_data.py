# src/smoke_data.py
from src.config import cfg
from src.loaders.semeval_es import load_semeval_from_dir
from src.asc_builder import expand_to_examples
from src.dataset import make_hf_dataset

def main():
    # Carga SemEval desde las rutas que configuraste en cfg.paths
    train_items = load_semeval_from_dir(cfg.paths.semeval_train_dir)
    test_items  = load_semeval_from_dir(cfg.paths.semeval_test_dir)
    instances = train_items + test_items

    # Expandir con ASC
    label_list = cfg.labels.label_list
    for it in instances:
        it["_expanded"] = list(expand_to_examples(it, label_list))

    # Tokenizar y armar DatasetDict
    ds, tok = make_hf_dataset(
        instances,
        label_list,
        cfg.models.model_name,
        cfg.labels.split,
        cfg.train.seed,
        cfg.train.max_len,
    )

    print(ds)
    print("Aspecto:", ds["train"][0]["aspect"])
    print("Texto:", ds["train"][0]["text"])
    print("Aux:", ds["train"][0]["aux"])

if __name__ == "__main__":
    main()
