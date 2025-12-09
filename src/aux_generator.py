# src/aux_generator.py
import random
from typing import Optional
from src.asc_heuristics import local_sentiment
from src.aspects import TRIGGERS

TEMPLATES_WITH_EVID = [
  "Respecto al aspecto {A}, se observa «{E}».",
  "Para el aspecto {A}, la evidencia es «{E}».",
  "En {A}, se aprecia «{E}».",
]
TEMPLATES_PRESENT = [
  "Respecto al aspecto {A}, hay mención sin evidencia concluyente.",
  "Para {A}, se registran señales pero no concluyentes.",
]
TEMPLATES_ABSENT = [
  "No hay evidencia suficiente para el aspecto {A}.",
  "El aspecto {A} no está explícitamente presente en el texto.",
]

def generate_aux(text: str, aspect: str, gold_polarity: Optional[str]=None) -> tuple[str,str]:
    """
    Devuelve (polaridad, oración_auxiliar) usando:
      - gold_polarity si viene del dataset,
      - si no: heurística local con triggers del aspecto.
    """
    # Caso con etiqueta dorada
    if gold_polarity and gold_polarity != "ninguno":
        tpl = random.choice(TEMPLATES_PRESENT)
        return gold_polarity, tpl.format(A=aspect, P=gold_polarity)

    # Heurística: elige el trigger mejor representativo (primero que aparezca)
    trig_used = None
    for trig in TRIGGERS.get(aspect, []):
        if trig.lower() in text.lower():
            trig_used = trig
            break

    if trig_used:
        pol, ev = local_sentiment(text, trig_used)
        if ev:
            tpl = random.choice(TEMPLATES_WITH_EVID)
            return pol, tpl.format(A=aspect, P=pol, E=ev)
        else:
            tpl = random.choice(TEMPLATES_PRESENT)
            return pol, tpl.format(A=aspect, P=pol)

    # Sin trigger: abstenerse
    tpl = random.choice(TEMPLATES_ABSENT)
    return "ninguno", tpl.format(A=aspect)
