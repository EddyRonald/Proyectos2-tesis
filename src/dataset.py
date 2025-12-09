from transformers import AutoTokenizer
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split

def make_hf_dataset(instances: list[dict], label_list: list[str], model_name: str, split_cfg: dict, seed: int, max_len: int=256):
    rows = []
    for it in instances:
        rows.extend(it["_expanded"])

    y = [r["label"] for r in rows]
    train_rows, rest_rows = train_test_split(rows, test_size=(1 - split_cfg["train"]), stratify=y, random_state=seed)

    y_rest = [r["label"] for r in rest_rows]
    val_size = split_cfg["val"] / (cfg_sum := (split_cfg["val"] + split_cfg["test"]))
    val_rows, test_rows = train_test_split(rest_rows, test_size=(1 - val_size), stratify=y_rest, random_state=seed)

    ds = DatasetDict({
        "train": Dataset.from_list(train_rows),
        "validation": Dataset.from_list(val_rows),
        "test": Dataset.from_list(test_rows),
    })

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    def tok_fn(batch):
        enc = tokenizer(
            batch["text"],
            text_pair=batch["aux"],
            truncation=True,
            max_length=max_len,
            padding=False,
        )
        enc["labels"] = [label_list.index(l) for l in batch["label"]]
        enc["implicit_flag"] = batch["implicit_flag"]
        enc["aspect"] = batch["aspect"]
        return enc

    ds = ds.map(tok_fn, batched=True)
    cols = ["input_ids","token_type_ids","attention_mask","labels"]
    keep = [c for c in cols if c in ds["train"].column_names] + ["implicit_flag","aspect","text","aux"]
    ds = ds.remove_columns([c for c in ds["train"].column_names if c not in keep])

    return ds, tokenizer

