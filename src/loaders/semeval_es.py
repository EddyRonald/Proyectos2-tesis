# src/loaders/semeval_es.py
import os, glob, re, unicodedata
import xml.etree.ElementTree as ET
from typing import List, Dict, Optional

# Mapeo de categorías SemEval → aspectos de proyecto
CATEGORY2ASPECT = {
    "FOOD#QUALITY": "comida",
    "FOOD#PRICES": "precio",
    "FOOD#STYLE_OPTIONS": "comida",
    "DRINKS#QUALITY": "comida",
    "DRINKS#STYLE_OPTIONS": "comida",
    "RESTAURANT#PRICES": "precio",
    "RESTAURANT#GENERAL": "calidad",
    "RESTAURANT#MISCELLANEOUS": "calidad",
    "SERVICE#GENERAL": "servicio",
    "AMBIENCE#GENERAL": "ambiente",
    "LOCATION#GENERAL": "ubicación",
}
POL2ES = {
    "positive": "positivo",
    "negative": "negativo",
    "neutral":  "neutro",
    "conflict": "neutro",
}

def _parse_xml_file(path: str) -> List[Dict]:
    root = ET.parse(path).getroot()
    items = []
    for sent in root.iter("sentence"):
        text_el = sent.find("text")
        if text_el is None or not (text_el.text and text_el.text.strip()):
            continue
        # normaliza espacios en el texto de la oración
        text = " ".join(text_el.text.split())

        aspects = []
        ac = sent.find("aspectCategories")
        if ac is not None:
            for op in ac.findall("aspectCategory"):
                cat = op.get("category")
                pol = op.get("polarity", "neutral").lower()
                a = CATEGORY2ASPECT.get(cat, "calidad")
                aspects.append((a, POL2ES.get(pol, "neutro"), "explicito"))

        at = sent.find("aspectTerms")
        if at is not None:
            for op in at.findall("aspectTerm"):
                pol = op.get("polarity", "neutral").lower()
                aspects.append(("calidad", POL2ES.get(pol, "neutro"), "explicito"))

        items.append(dict(text=text, aspects=aspects, source=os.path.basename(path)))
    return items

# ---- NUEVO: normalizador y deduplicación/filtrado --------------------------

def _norm_text(t: str) -> str:
    """Normaliza texto para comparación: NFKC + recorte y colapso de espacios."""
    t = unicodedata.normalize("NFKC", t)
    t = re.sub(r"\s+", " ", t.strip())
    return t

def load_semeval_from_dir(
    dir_path: str,
    exclude_texts: Optional[set] = None,
    dedupe_within: bool = True,
) -> List[Dict]:
    """
    Lee todos los XML dentro de una carpeta (p. ej. .../TRAIN-DT/SemEval).

    Parámetros:
      - exclude_texts: conjunto de textos (en crudo) a excluir si coinciden
        (útil para evitar fuga: al cargar TEST, excluye lo que ya está en TRAIN).
      - dedupe_within: si True, elimina duplicados dentro del propio directorio.

    Retorna:
      Lista de items [{'text':..., 'aspects':..., 'source':...}, ...]
    """
    if not os.path.isdir(dir_path):
        raise FileNotFoundError(f"No existe la carpeta: {dir_path}")

    candidates = glob.glob(os.path.join(dir_path, "*.xml"))
    if not candidates:
        # algunos dumps tienen nombres sin extensión .xml (p. ej. SemEval-TRAIN)
        candidates = [fp for fp in glob.glob(os.path.join(dir_path, "*")) if os.path.isfile(fp)]

    items: List[Dict] = []
    for fp in candidates:
        try:
            items.extend(_parse_xml_file(fp))
        except ET.ParseError:
            # ignora archivos que no son XML válidos
            continue

    if not items:
        raise FileNotFoundError(f"No se encontró XML válido de SemEval en: {dir_path}")

    # prepara conjuntos normalizados para filtrar
    norm_exclude = set()
    if exclude_texts:
        norm_exclude = {_norm_text(t) for t in exclude_texts}

    seen = set()
    filtered: List[Dict] = []
    for it in items:
        ntext = _norm_text(it["text"])
        # excluir si aparece en otro split
        if norm_exclude and ntext in norm_exclude:
            continue
        # eliminar duplicados dentro del mismo directorio
        if dedupe_within and ntext in seen:
            continue
        seen.add(ntext)
        filtered.append(it)

    return filtered

def load_semeval_split(root_dir: str, split: str = "train") -> List[Dict]:
    """
    Compatibilidad con la otra firma:
      - root_dir: carpeta raíz que contiene TRAIN-DT/ y TEST-DT/
      - split   : 'train' o 'test'
    Internamente delega a load_semeval_from_dir.
    """
    split = split.lower()
    if split == "train":
        return load_semeval_from_dir(os.path.join(root_dir, "TRAIN-DT", "SemEval"))
    elif split == "test":
        return load_semeval_from_dir(os.path.join(root_dir, "TEST-DT", "SemEval"))
    else:
        raise ValueError("split debe ser 'train' o 'test'")

def load_semeval_dir(dir_path: str):
    return load_semeval_from_dir(dir_path)



