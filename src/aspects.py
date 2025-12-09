# Lista de aspectos que generamos por cada oración
ASPECTS = [
    "comida", "servicio", "precio", "ambiente", "ubicación",
    "limpieza", "atención", "calidad", "entrega"
]

# Palabras disparadoras (para la heurística local)
TRIGGERS = {
    "comida":     ["comida","plato","sabor","cocina","menú","menu","postre"],
    "servicio":   ["servicio","mozo","mesero","camarero","atención","atencion","personal"],
    "precio":     ["precio","coste","costo","caro","barato","cuenta"],
    "ambiente":   ["ambiente","música","musica","ruido","decoración","decoracion"],
    "ubicación":  ["ubicación","ubicacion","lugar","zona","sitio","localización","localizacion"],
    "limpieza":   ["limpieza","sucio","higiene","ordenado"],
    "atención":   ["atención","atencion","trato","amabilidad"],
    "calidad":    ["calidad","bueno","malo","excelente","pésimo","pesimo"],
    "entrega":    ["entrega","reparto","delivery","llegó","llego","envío","envio"],
}
