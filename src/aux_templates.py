# src/aux_templates.py
import random

# Plantillas cuando el aspecto está presente
TEMPLATES_PRESENT = [
    "El aspecto es {A}. El sentimiento es {P}.",
    "Se evalúa el aspecto {A}. La polaridad es {P}.",
    "Respecto al aspecto {A}, el sentimiento es {P}.",
    "En el aspecto {A}, la opinión es {P}.",
    "Para el aspecto {A}, la valoración es {P}.",
]

# Plantillas cuando el aspecto NO está presente
TEMPLATES_ABSENT = [
    "El aspecto {A} no está presente.",
    "No se menciona el aspecto {A}.",
    "No hay opinión sobre el aspecto {A}.",
]

def make_aux(aspect: str, polarity: str) -> str:
    """
    Devuelve una oración auxiliar según el aspecto y la polaridad.
    Si la polaridad es 'ninguno', se usa una plantilla de ausencia.
    """
    if polarity == "ninguno":
        template = random.choice(TEMPLATES_ABSENT)
    else:
        template = random.choice(TEMPLATES_PRESENT)
    return template.format(A=aspect, P=polarity)
