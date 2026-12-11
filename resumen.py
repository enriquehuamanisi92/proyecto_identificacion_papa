import json
import pandas as pd
from datos import ROOT

def resumir():
    rows=[json.loads(p.read_text()) for p in (ROOT/'resultados').glob('*/metricas.json')]
    if not rows: print('Sin resultados nuevos. Ejecute los experimentos.'); return
    df=pd.DataFrame(rows); df.to_csv(ROOT/'resultados'/'comparacion.csv',index=False)
    # No agregar pruebas distintas ni mezclar configuraciones de entrenamiento.
    keys=['tarea','scope','experimento','manifest_sha256','test_sha256','epochs','batch','lr','checkpoint']
    summary=df.groupby(keys,dropna=False).agg(n=('f1_macro','size'),accuracy_media=('accuracy','mean'),f1_media=('f1_macro','mean'),f1_sd=('f1_macro','std')).reset_index()
    summary.to_csv(ROOT/'resultados'/'resumen_semillas.csv',index=False)
    print(df[['tarea','scope','experimento','seed','n_real','n_sintetico','n_test','accuracy','f1_macro']].to_string(index=False))
if __name__=='__main__': resumir()
