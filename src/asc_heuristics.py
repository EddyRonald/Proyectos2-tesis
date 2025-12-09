# src/asc_heuristics.py
import re
from typing import List, Tuple, Optional


POS = {
    "excelente","buen","bueno","genial","rico","delicioso","amable","rápido","agil","ágil",
    "limpio","correcto","agradable","acogedor","barato","económico","recomendable","perfecto",
}
NEG = {
    "malo","pésimo","pesimo","terrible","frío","fria","fría","tardó","tardo","lento","demora",
    "caro","carísima","carisima","sucio","salado","crudo","pequeño","pequeno","escaso",
    "defectuoso","horrible","pobre","desagradable",
}

NEGATORS = {"no","nunca","jamás","jamas","ni"}
INTENSIFIERS_POS = {"muy","sumamente","bastante","super","súper","recontra"}
INTENSIFIERS_NEG = {"demasiado","excesivamente"}

WORD = r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+"

def _tokenize(text: str) -> List[str]:
    return re.findall(WORD, text.lower())

def _window(tokens: List[str], center_idx: int, width: int = 6) -> Tuple[int,int]:
    a = max(0, center_idx - width)
    b = min(len(tokens), center_idx + width + 1)
    return a, b

def _score_span(span: List[str]) -> Tuple[float, Optional[str]]:
    score = 0.0
    best_evidence = None

    for i, tok in enumerate(span):
        base = 0.0
        if tok in POS: base = 1.0
        elif tok in NEG: base = -1.0
        if base == 0.0:
            continue

        # Intensificadores
        if i-1 >= 0 and span[i-1] in INTENSIFIERS_POS: base *= 1.5
        if i-1 >= 0 and span[i-1] in INTENSIFIERS_NEG: base *= 1.5

        # Negadores
        for k in (1,2,3):
            if i-k >= 0 and span[i-k] in NEGATORS:
                base *= -1
                break

        score += base
        start = max(0, i-1); end = min(len(span), i+2)
        best_evidence = " ".join(span[start:end])

    return score, best_evidence

def local_sentiment(text: str, trigger: str) -> Tuple[str, Optional[str]]:
    toks = _tokenize(text)
    trig = trigger.lower()
    idxs = [i for i,t in enumerate(toks) if t == trig]
    if not idxs:
        score, ev = _score_span(toks)
        lab = "positivo" if score>0 else "negativo" if score<0 else "neutro"
        return lab, ev

    best = (0.0, None)
    for i in idxs:
        a,b = _window(toks, i, width=6)
        s, ev = _score_span(toks[a:b])
        if abs(s) > abs(best[0]):
            best = (s, ev)

    score, ev = best
    lab = "positivo" if score>0 else "negativo" if score<0 else "neutro"
    return lab, ev
