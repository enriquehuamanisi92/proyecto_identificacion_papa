"""Importación opcional del dataset de campo público de Indonesia, tarea separada."""
from datos import ROOT,COLS,read_csv,sha
import pandas as pd

def importar():
    csv=ROOT/'datos'/'publicos'/'registro.csv'
    old=read_csv(csv)
    cached=old[old.fuente.str.startswith('Shabrina et al.')]
    if len(cached)==3076 and all((ROOT/r).is_file() for r in cached.ruta):
        print('AgML local: 3076 fotografías existentes'); return
    print('Descargando AgML (aprox. 755 MB de origen)...')
    from datasets import load_dataset
    from tqdm.auto import tqdm
    ds=load_dataset('Project-AgML/potato_leaf_disease_classification',split='train')
    mapping={'bacteria':'bacteria_general','fungi':'hongo_general','healthy':'sana','nematode':'nematodo_general','pest':'plaga_general','phytopthora':'fitofthora_general','phytophthora':'fitofthora_general','virus':'virus_general'}
    folder=ROOT/'datos'/'publicos'/'agml'; folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    for i,row in enumerate(tqdm(ds,desc="Guardando fotos AgML")):
        label=ds.features['label'].int2str(row['label']).lower(); clase=mapping[label]
        p=folder/clase/f'{i:05d}.jpg'; p.parent.mkdir(parents=True,exist_ok=True); row['image'].convert('RGB').save(p,quality=95)
        rows.append(dict(ruta=str(p.relative_to(ROOT)),tarea='agentes',clase=clase,origen='publico',fuente='Shabrina et al. DOI:10.17632/ptz377bwb8.1; Project-AgML',grupo='agml:'+sha(p),metodo='etiqueta de fuente',evidencia='https://data.mendeley.com/datasets/ptz377bwb8/1',revisor='etiqueta publicada (no validación local)',estado='aprobado',licencia='CC BY 4.0 según ficha AgML'))
    csv=ROOT/'datos'/'publicos'/'registro.csv'; old=read_csv(csv); new=pd.DataFrame(rows).reindex(columns=COLS,fill_value=''); old=old[~old.fuente.str.startswith('Shabrina et al.')]; pd.concat([old,new],ignore_index=True).to_csv(csv,index=False)
    print(f'{len(rows)} imágenes públicas importadas. No representan fotos propias ni permiten inferir especies específicas.')
if __name__=='__main__': importar()
