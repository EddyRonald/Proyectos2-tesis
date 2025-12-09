# src/asc_builder.py
from typing import Iterable, Dict
from src.aspects import ASPECTS
from src.aux_generator import generate_aux

def expand_to_examples(item: Dict, label_list: list[str]) -> Iterable[Dict]:
    text = item["text"]
    gold = {a: (p, iex) for (a, p, iex) in item.get("aspects", [])}

    for aspect in ASPECTS:
        # Caso 1: el aspecto tiene una etiqueta dorada en el XML
        if aspect in gold:
            gold_polarity = gold[aspect][0]   # ej. "positivo", "negativo", "neutro"
            implicit_flag = 1 if gold[aspect][1] == "implicito" else 0
            _, aux = generate_aux(text, aspect, gold_polarity=None)

            # Usamos la etiqueta dorada como label
            polarity = gold_polarity

        # Caso 2: el aspecto no tiene etiqueta 
        else:
            polarity, aux = generate_aux(text, aspect, gold_polarity=None)
            implicit_flag = 1 if polarity != "ninguno" else 0
            if polarity not in label_list:
                polarity = "ninguno"

        yield {
            "text": text,
            "aux": aux,
            "aspect": aspect,
            "label": polarity if polarity in label_list else "ninguno",
            "implicit_flag": implicit_flag,
        }
