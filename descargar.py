"""Descarga reproducible de imágenes públicas a la carpeta del proyecto."""
from pathlib import Path
import shutil
from datos import ROOT, BASE, public_kaggle, sha

KAGGLE_LOCAL=ROOT/'datos'/'publicos'/'kaggle'

def descargar_kaggle(origen=None):
    """Copia imágenes de Kaggle a disco local; admite una copia ya descargada."""
    KAGGLE_LOCAL.mkdir(parents=True, exist_ok=True)
    if origen is None and (KAGGLE_LOCAL/'descarga_completa.txt').exists():
        rows=public_kaggle(KAGGLE_LOCAL)
        if len(rows)==int((KAGGLE_LOCAL/'descarga_completa.txt').read_text().strip()):
            print(f'Kaggle local: {len(rows)} imágenes existentes'); return KAGGLE_LOCAL
    if origen is None:
        import kagglehub
        print('Descargando Kaggle...')
        origen=kagglehub.dataset_download('faysalmiah1721758/potato-dataset')
    rows=public_kaggle(origen)
    for r in rows:
        p=Path(r['ruta']); target=KAGGLE_LOCAL/({BASE[0]:'early_blight',BASE[1]:'late_blight',BASE[2]:'healthy'}[r['clase']])/(sha(p)+p.suffix.lower())
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists(): shutil.copy2(p,target)
    n=len(public_kaggle(KAGGLE_LOCAL))
    (KAGGLE_LOCAL/'descarga_completa.txt').write_text(str(n),encoding='utf8')
    print(f'Kaggle: {n} imágenes locales en {KAGGLE_LOCAL}')
    return KAGGLE_LOCAL

if __name__=='__main__':
    descargar_kaggle()
    from importar_agml import importar
    importar()
