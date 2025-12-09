"""
from src.loaders.semeval_es import load_semeval_from_dir
from src.config import cfg

tr = load_semeval_from_dir(cfg.paths.semeval_train_dir)
te = load_semeval_from_dir(cfg.paths.semeval_test_dir)

s_tr = {x['text'].strip() for x in tr}
s_te = {x['text'].strip() for x in te}

print('Train únicos:', len(s_tr), ' Test únicos:', len(s_te))
print('Intersección TRAIN vs TEST:', len(s_tr & s_te))
"""
import re
from src.loaders.semeval_es import load_semeval_from_dir
from src.asc_builder import expand_to_examples
from src.config import cfg

items_te = load_semeval_from_dir(cfg.paths.semeval_test_dir, exclude_texts={})
ex = []
for it in items_te:
    ex.extend(expand_to_examples(it, cfg.labels.label_list))

auxs = [e["aux"].lower() for e in ex]
bad = [a for a in auxs if re.search(r"\b(positivo|negativo|neutro)\b", a)]
print("Aux con etiqueta explícita:", len(bad))
if bad[:3]: 
    print("Ejemplos:", bad[:3])