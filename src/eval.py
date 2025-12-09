# src/eval.py
import os, json, numpy as np, pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer
from src.config import cfg
from src.loaders.semeval_es import load_semeval_from_dir
from src.asc_builder import expand_to_examples
from src.metrics import compute_metrics

def build_test_dataset(tokenizer):
    # SOLO TEST OFICIAL
    items_te = load_semeval_from_dir(cfg.paths.semeval_test_dir)
    ex_te = []
    for it in items_te:
        ex_te.extend(expand_to_examples(it, cfg.labels.label_list))

    # tokenización con el MISMO tokenizer del modelo
    def tok_fn(batch):
        enc = tokenizer(
            batch["text"], text_pair=batch["aux"],
            truncation=True, max_length=cfg.train.max_len, padding=False
        )
        enc["labels"] = [cfg.labels.label_list.index(y) for y in batch["label"]]
        return enc

    ds_test = Dataset.from_list(ex_te).map(tok_fn, batched=True)
    ds_test.set_format(type="torch",
        columns=["input_ids","token_type_ids","attention_mask","labels"])
    return ds_test

def main(model_dir="runs/beto_asc/best"):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)

    ds_test = build_test_dataset(tokenizer)
    trainer = Trainer(model=model, tokenizer=tokenizer, compute_metrics=compute_metrics)

    metrics = trainer.evaluate(ds_test)
    preds = np.argmax(trainer.predict(ds_test).predictions, axis=-1)
    y = np.array(ds_test["labels"])

    inv = {i: name for i, name in enumerate(cfg.labels.label_list)}
    rows = []
    for i in range(len(ds_test)):
        rows.append({
            "text": ds_test["text"][i],
            "aux": ds_test["aux"][i],
            "aspect": ds_test["aspect"][i],
            "implicit_flag": int(ds_test["implicit_flag"][i]) if "implicit_flag" in ds_test.column_names else 0,
            "y_true": inv[y[i]],
            "y_pred": inv[preds[i]],
        })

    outdir = os.path.dirname(model_dir)
    os.makedirs(outdir, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(outdir, "preds_test_eval.csv"), index=False, encoding="utf-8")
    with open(os.path.join(outdir, "metrics_eval.json"), "w", encoding="utf-8") as f:
        json.dump({k: float(v) for k, v in metrics.items()}, f, indent=2)

    print(metrics)

if __name__ == "__main__":
    main()
