# src/demo_aux_sentences.py
from src.config import cfg
from src.asc_builder import expand_to_examples
from src.loaders.semeval_es import load_semeval_from_dir
# from src.loaders.tass import load_tass_from_dir  # actívalo si usas TASS
import pandas as pd

def load_items(dataset: str):
    dataset = dataset.lower()
    if dataset == "semeval":
        items = load_semeval_from_dir(cfg.paths.semeval_train_dir)
        items += load_semeval_from_dir(cfg.paths.semeval_test_dir)
    elif dataset == "tass":
        from src.loaders.tass import load_tass_from_dir
        items  = load_tass_from_dir(cfg.paths.tass_train_dir)
        items += load_tass_from_dir(cfg.paths.tass_test_dir)
    else:
        raise ValueError("dataset debe ser 'semeval' o 'tass'")
    return items

def build_df(items):
    label_list = cfg.labels.label_list
    rows = []
    for it in items:
        for ex in expand_to_examples(it, label_list):
            rows.append({
                "texto_original": ex["text"],
                "aspecto": ex["aspect"],
                "polaridad": ex["label"],
                "oracion_auxiliar": ex["aux"],
                "es_implicito": ex["implicit_flag"],
            })
    return pd.DataFrame(rows)

def balance_by(df, per_aspect=5):
    """Devuelve una muestra balanceada por aspecto y polaridad (si hay suficientes)."""
    out = []
    for a, g in df.groupby("aspecto"):
        # intenta balancear por polaridad dentro de cada aspecto
        for p, gp in g.groupby("polaridad"):
            out.append(gp.sample(n=min(per_aspect, len(gp)), random_state=42))
    if out:
        return pd.concat(out).sample(frac=1.0, random_state=42).reset_index(drop=True)
    return df

def main(dataset="semeval", per_aspect=5):
    print(f"Generando oraciones auxiliares para: {dataset.upper()}")
    items = load_items(dataset)

    # 1) completo
    df_all = build_df(items)
    out_all = f"runs/demo_aux_{dataset}_ALL.csv"
    df_all.to_csv(out_all, index=False, encoding="utf-8")
    print(f"✅ CSV completo: {out_all}  (filas={len(df_all)})")

    # 2) filtrado: solo ejemplos con A/P anotados (polaridad ≠ 'ninguno')
    df_good = df_all[df_all["polaridad"] != "ninguno"].copy()
    out_good = f"runs/demo_aux_{dataset}_GOOD.csv"
    if len(df_good):
        # muestreo balanceado para la demo
        df_bal = balance_by(df_good, per_aspect=per_aspect)
        df_bal.to_csv(out_good, index=False, encoding="utf-8")
        print(f"✅ CSV filtrado/balanceado: {out_good}  (filas={len(df_bal)})")
        print("\n=== Muestra (filtrado) ===")
        print(df_bal.head(30).to_string(index=False))
    else:
        print("⚠️ No se encontraron ejemplos con aspecto/polaridad anotados en este dataset.")

if __name__ == "__main__":
    # Cambia a 'tass' si quieres ese dataset
    main(dataset="semeval", per_aspect=5)
