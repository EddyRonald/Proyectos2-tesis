# src/loaders/tass.py
import os, glob, csv, re, unicodedata
import xml.etree.ElementTree as ET
from typing import List, Dict, Optional

POL2ES = {
    "P": "positivo", "N": "negativo", "NEU": "neutro", "NONE": "neutro",
    "positive": "positivo", "negative": "negativo", "neutral": "neutro",
    "positivo": "positivo", "negativo": "negativo", "neutro": "neutro",
}

def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).strip()
    s = re.sub(r"\s+", " ", s)
    return s

def _parse_tsv(path: str) -> List[Dict]:
    items = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        # intenta dialectos comunes de TASS
        sniffer = csv.Sniffer()
        sample = f.read(4096)
        f.seek(0)
        dialect = sniffer.sniff(sample, delimiters="\t,;")
        reader = csv.DictReader(f, dialect=dialect)
        # columnas típicas: id, tweet/text, sentiment/polarity
        for row in reader:
            text = row.get("tweet") or row.get("text") or row.get("content") or ""
            pol  = row.get("sentiment") or row.get("polarity") or row.get("label") or ""
            text = _norm(text)
            if not text:
                continue
            pol = POL2ES.get(str(pol).strip().upper(), "neutro")
            # Estrategia segura: un único aspecto "calidad" marcado implícito
            aspects = [("calidad", pol, "implicito")]
            items.append(dict(text=text, aspects=aspects, source=os.path.basename(path)))
    return items

def _parse_xml(path: str) -> List[Dict]:
    items = []
    root = ET.parse(path).getroot()
    # Formatos comunes: <tweet><content>...</content><sentiment>...</sentiment></tweet>
    for tw in root.iter():
        if tw.tag.lower() in {"tweet", "item", "document"}:
            text_el = tw.find("content") or tw.find("text")
            pol_el  = tw.find("sentiment") or tw.find("polarity") or tw.find("label")
            text = _norm(text_el.text if text_el is not None and text_el.text else "")
            if not text:
                continue
            pol = _norm(pol_el.text if pol_el is not None and pol_el.text else "")
            pol = POL2ES.get(pol.upper(), "neutro")
            aspects = [("calidad", pol, "implicito")]
            items.append(dict(text=text, aspects=aspects, source=os.path.basename(path)))
    return items

def load_tass_from_dir(dir_path: str,
                       exclude_texts: Optional[set] = None,
                       dedupe_within: bool = True) -> List[Dict]:
    """
    Lee todos los archivos TASS (TSV o XML) de un directorio y devuelve
    items con el formato del proyecto: {'text', 'aspects', 'source'}.
    - exclude_texts: textos (crudos) a excluir (evita fuga vs SemEval-TRAIN).
    - dedupe_within: elimina duplicados internos por texto normalizado.
    """
    if not os.path.isdir(dir_path):
        raise FileNotFoundError(f"No existe la carpeta: {dir_path}")

    files = []
    files += glob.glob(os.path.join(dir_path, "*.tsv"))
    files += glob.glob(os.path.join(dir_path, "*.csv"))
    files += glob.glob(os.path.join(dir_path, "*.xml"))
    if not files:
        # algunos dumps están sin extensión clara
        files = [fp for fp in glob.glob(os.path.join(dir_path, "*")) if os.path.isfile(fp)]

    out: List[Dict] = []
    for fp in files:
        try:
            if fp.lower().endswith((".tsv", ".csv")):
                out.extend(_parse_tsv(fp))
            elif fp.lower().endswith(".xml"):
                out.extend(_parse_xml(fp))
            else:
                # intenta TSV por defecto
                out.extend(_parse_tsv(fp))
        except Exception:
            continue

    # filtro de duplicados y exclusiones
    seen = set()
    ex = {_norm(t) for t in (exclude_texts or set())}
    filtered = []
    for it in out:
        ntext = _norm(it["text"])
        if ntext in ex:      # excluye textos que ya están en SemEval-TRAIN
            continue
        if dedupe_within and ntext in seen:
            continue
        seen.add(ntext)
        filtered.append(it)
    return filtered
