import os, json, random
import numpy as np
from dataclasses import asdict
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, EarlyStoppingCallback, set_seed
)
from datasets import Dataset
from src.config import cfg
from src.loaders.semeval_es import load_semeval_from_dir
from src.loaders.tass import load_tass_from_dir
from src.asc_builder import expand_to_examples
from src.dataset import make_hf_dataset
from src.metrics import compute_metrics


def main():
    set_seed(cfg.train.seed)
    random.seed(cfg.train.seed)

    # ========= 1) TRAIN/VAL =========
    # 1.1 SemEval-TRAIN (base)
    items_tr = load_semeval_from_dir(cfg.paths.semeval_train_dir)

    # 1.2 TASS-TRAIN (sumar sin fuga y con control de tamaño)
    #     Excluimos textos que ya estén en SemEval-TRAIN.
    tass_tr_all = load_tass_from_dir(
        cfg.paths.tass_train_dir,
        exclude_texts={it["text"] for it in items_tr}
    )

    # Control simple del aporte de TASS para no desbalancear (50% de SemEval por defecto).
    # Si tienes un hyper en cfg, puedes leerlo; si no, usa este valor.
    tass_ratio = getattr(getattr(cfg, "data", object()), "tass_ratio", 0.5)
    max_tass = int(tass_ratio * len(items_tr))
    tass_tr = random.sample(tass_tr_all, k=min(max_tass, len(tass_tr_all)))

    # Mezcla final para TRAIN/VAL
    items_tr += tass_tr

    # Expansión ASC (genera ejemplos por aspecto)
    for it in items_tr:
        it["_expanded"] = list(expand_to_examples(it, cfg.labels.label_list))

    # Construye dataset HF y tokenizer (split 80/10/10 interno para train/val/test_holdout)
    ds_tv, tokenizer = make_hf_dataset(
        items_tr,
        cfg.labels.label_list,
        cfg.models.model_name,
        cfg.labels.split,          # p. ej. {"train":0.8,"validation":0.1,"test":0.1}
        cfg.train.seed,
        cfg.train.max_len,
    )

    # ========= 2) TEST OFICIAL (SemEval-TEST) =========
    # Excluye cualquier texto que esté en el TRAIN (SemEval + TASS) para cero fuga.
    items_te = load_semeval_from_dir(
        cfg.paths.semeval_test_dir,
        exclude_texts={it["text"] for it in items_tr}
    )

    ex_te = []
    for it in items_te:
        ex_te.extend(expand_to_examples(it, cfg.labels.label_list))

    def tok_fn(batch):
        enc = tokenizer(
            batch["text"], text_pair=batch["aux"],
            truncation=True, max_length=cfg.train.max_len, padding=False
        )
        enc["labels"] = [cfg.labels.label_list.index(y) for y in batch["label"]]
        # preserva implicit_flag para métricas de implícitos
        enc["implicit_flag"] = batch["implicit_flag"]
        return enc

    ds_test = Dataset.from_list(ex_te).map(tok_fn, batched=True)
    ds_test.set_format(
        type="torch",
        columns=["input_ids", "token_type_ids", "attention_mask", "labels", "implicit_flag"]
    )

    # ========= 3) Modelo y Trainer =========
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.models.model_name, num_labels=len(cfg.labels.label_list)
    )

    outdir = os.path.join(cfg.paths.runs_dir, "beto_asc")
    args = TrainingArguments(
        output_dir=outdir,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        per_device_train_batch_size=cfg.train.batch_size,
        per_device_eval_batch_size=cfg.train.batch_size,
        learning_rate=cfg.train.lr,
        num_train_epochs=cfg.train.epochs,
        warmup_ratio=cfg.train.warmup_ratio,
        weight_decay=cfg.train.weight_decay,
        logging_steps=cfg.train.logging_steps,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        gradient_accumulation_steps=cfg.compute.grad_accum_steps,
        gradient_checkpointing=cfg.compute.gradient_checkpointing,
        fp16=cfg.compute.fp16,
        save_total_limit=2,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds_tv["train"],
        eval_dataset=ds_tv["validation"],
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    # ========= 4) Entrena =========
    trainer.train()
    best_dir = os.path.join(outdir, "best")
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)

    # ========= 5) Eval interna (val) y externa (TEST oficial) =========
    metrics_val = trainer.evaluate(ds_tv["validation"])
    metrics_test = trainer.evaluate(ds_test)

    # F1 en implícitos (solo en TEST oficial)
    preds = np.argmax(trainer.predict(ds_test).predictions, axis=-1)
    y = np.array(ds_test["labels"])
    impl = np.array(ds_test["implicit_flag"])
    from sklearn.metrics import f1_score
    f1_impl = f1_score(y[impl == 1], preds[impl == 1], average="macro") if (impl == 1).any() else float("nan")

    print("\n=== RESUMEN ===")
    print(f"Counts -> SemEval+TASS TRAIN: {len(items_tr)}  | SemEval TEST: {len(items_te)}")
    print("Val:", metrics_val)
    print("Test (oficial):", metrics_test)
    print("Test F1 implícitos:", f1_impl)


if __name__ == "__main__":
    main()
