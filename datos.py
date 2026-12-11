"""Inventario auditable y particiones; ejecutar desde la raíz del proyecto."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent
BASE = ['tizon_temprano','tizon_tardio','sana']
TASKS = {'hojas': BASE+['helada','marchitez_bacteriana','dano_insectos'],
         'plagas':['gorgojo_andino_adulto','larva_gorgojo_andino','pulguilla','pulgon','larva_polilla_papa'],
         'agentes':['sana','bacteria_general','hongo_general','fitofthora_general','virus_general','nematodo_general','plaga_general']}
COLS = ['ruta','tarea','clase','origen','fuente','grupo','planta','fecha','lugar','variedad','temperatura_c','severidad','metodo','evidencia','revisor','estado','licencia']
EXT = {'.jpg','.jpeg','.png','.webp','.bmp'}

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def hashes(p):
    with Image.open(p) as im:
        im = ImageOps.exif_transpose(im).convert('RGB')
        pix = hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
        a=np.asarray(im.convert('L').resize((9,8),Image.Resampling.LANCZOS))
        dh=int(''.join('1' if b else '0' for b in (a[:,1:]>a[:,:-1]).ravel()),2)
    return pix, f'{dh:016x}'

def read_csv(p):
    return pd.read_csv(p,dtype=str,keep_default_na=False)

def public_kaggle(path):
    rows=[]
    for p in sorted(Path(path).rglob('*')):
        if not p.is_file() or p.suffix.lower() not in EXT: continue
        parts=[x.lower() for x in p.parts[:-1]]
        matches=[v for k,v in [('early_blight',BASE[0]),('late_blight',BASE[1]),('healthy',BASE[2])] if any(k in x for x in parts)]
        if len(matches)!=1: continue
        rows.append(dict(ruta=str(p.resolve()),tarea='hojas',clase=matches[0],origen='publico',fuente='Kaggle:faysalmiah1721758/potato-dataset',grupo='publico:'+sha(p),metodo='etiqueta de fuente',estado='aprobado',licencia='consultar ficha Kaggle'))
    if not rows: raise ValueError('No se encontraron imágenes Kaggle con etiquetas reconocidas')
    return rows

def manifest(kaggle=None):
    rows=public_kaggle(kaggle) if kaggle else []
    for name in ['campo','publicos']:
        p=ROOT/'datos'/name/'registro.csv'
        for r in read_csv(p).to_dict('records'):
            if r['estado']!='aprobado': continue
            expected='campo' if name=='campo' else 'publico'
            if r['origen']!=expected: raise ValueError(f'Origen incorrecto: {r}')
            required=['ruta','tarea','clase','fuente','grupo','metodo','evidencia','revisor','licencia']
            if expected=='campo': required+=['planta','fecha','lugar','variedad']
            if any(not r[k].strip() for k in required): raise ValueError(f'Metadatos faltantes: {r}')
            if r['clase']=='marchitez_bacteriana' and r['metodo'] not in ['laboratorio','diagnostico_especializado']:
                raise ValueError('Marchitez bacteriana requiere laboratorio o diagnóstico especializado y evidencia')
            if r['clase']=='helada' and expected=='campo' and not r['temperatura_c']: raise ValueError('Helada requiere dato de temperatura y evidencia de evento')
            r['ruta']=str((ROOT/r['ruta']).resolve())
            rows.append(r)
    if not rows: raise ValueError('No existen datos aprobados; complete registro.csv o descargue Kaggle')
    df=pd.DataFrame(rows).fillna('')
    for c in COLS:
        if c not in df: df[c]=''
    out=[]
    for r in df.to_dict('records'):
        if r['clase'] not in TASKS.get(r['tarea'],[]): raise ValueError(f'Clase no permitida: {r}')
        r['sha256']=sha(r['ruta']); r['pixel_hash'],r['dhash']=hashes(r['ruta'])
        out.append(r)
    df=pd.DataFrame(out)
    # Verificar coherencia de grupos por planta para cada lugar, incluso entre tareas.
    f=df[df.origen=='campo']
    if len(f) and (f.groupby(['lugar','planta']).grupo.nunique()>1).any(): raise ValueError('Una planta figura en varios grupos; corrija grupos')
    # Duplicados exactos decodificados: conservar campo antes de fuente pública.
    conflicts=df.groupby('pixel_hash')['clase'].nunique()
    if (conflicts>1).any(): raise ValueError('Imágenes idénticas con etiquetas distintas; revisar inventario')
    df['priority']=df.origen.map({'campo':0,'publico':1})
    df=df.sort_values(['priority','ruta']).drop_duplicates('pixel_hash').drop(columns='priority').reset_index(drop=True)
    return df

def choose_split(df,seed=42):
    """Busca partición de grupos 70/15/15 con presencia de cada etiqueta en cada bloque."""
    df=df.reset_index(drop=True).copy()
    if df.empty: return df.assign(split=pd.Series(dtype=str))
    labels=df.tarea+'::'+df.clase
    if (df.assign(label=labels).groupby('label').grupo.nunique()<3).any():
        raise ValueError('Se necesitan al menos 3 grupos independientes por clase para train/val/test')
    y=labels.to_numpy(); classes=set(y); g=df.grupo.to_numpy(); best=None
    allidx=np.arange(len(df))
    # Usar mismas particiones para todas las tareas que comparten grupo.
    for tr,rest in GroupShuffleSplit(n_splits=100,test_size=.30,random_state=seed).split(allidx,groups=g):
        if set(y[tr])!=classes or set(y[rest])!=classes or len(set(g[rest]))<2: continue
        for va0,te0 in GroupShuffleSplit(n_splits=12,test_size=.5,random_state=seed).split(rest,groups=g[rest]):
            va,te=rest[va0],rest[te0]
            if set(y[va])!=classes or set(y[te])!=classes: continue
            parts=[tr,va,te]; targets=[.7,.15,.15]
            score=sum(abs((y[p]==c).sum()/(y==c).sum()-t) for p,t in zip(parts,targets) for c in classes)
            if best is None or score<best[0]: best=(score,parts)
    if best is None: raise ValueError('No se pudo repartir sin perder clases: recolecte más grupos independientes')
    df['split']=''
    for p,s in zip(best[1],['train','val','test']): df.loc[p,'split']=s
    return df

def audit_near(df,output):
    # dHash: candidatos, no prueba de identidad. Coste O(n²).
    a=list(zip(df.ruta,df.split,df.dhash,df.origen)); rows=[]
    for i,(p,s,h,o) in enumerate(a):
        for q,t,j,u in a[i+1:]:
            if s==t: continue
            dist=(int(h,16)^int(j,16)).bit_count()
            if dist<=3: rows.append([p,s,o,q,t,u,dist])
    pd.DataFrame(rows,columns=['ruta_a','split_a','origen_a','ruta_b','split_b','origen_b','distancia']).to_csv(output,index=False)
    return len(rows)

def prepare(kaggle=None,seed=42):
    df=manifest(kaggle)
    chunks=[choose_split(df[df.origen==o],seed) for o in ['campo','publico'] if (df.origen==o).any()]
    df=pd.concat(chunks,ignore_index=True)
    out=ROOT/'particiones'; out.mkdir(exist_ok=True)
    dest=out/'manifest.csv'; df.to_csv(dest,index=False)
    (out/'auditoria_aprobada.txt').unlink(missing_ok=True)
    counts=df.groupby(['tarea','origen','clase','split']).size().rename('n').reset_index(); counts.to_csv(out/'conteos.csv',index=False)
    n=audit_near(df,out/'duplicados_candidatos.csv')
    print(counts.to_string(index=False)); print(f'Candidatos dHash entre particiones: {n}. Revisar antes de entrenar.')
    return df

def approve_audit():
    p=ROOT/'particiones'; n=len(read_csv(p/'duplicados_candidatos.csv'))
    print(f'Confirma manualmente la revisión de {n} candidatos. Si hay duplicados reales, corrige el inventario y ejecuta preparar de nuevo.')
    (p/'auditoria_aprobada.txt').write_text(sha(p/'manifest.csv'),encoding='utf-8')

def checked_manifest():
    p=ROOT/'particiones'; m=p/'manifest.csv'; token=p/'auditoria_aprobada.txt'
    if not token.exists() or token.read_text().strip()!=sha(m): raise ValueError('Revisar candidatos y ejecutar datos.py aprobar-auditoria antes de entrenar')
    df=read_csv(m)
    for r in df.itertuples():
        if sha(r.ruta)!=r.sha256: raise ValueError(f'Imagen modificada: {r.ruta}')
    return df

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('accion',choices=['preparar','aprobar-auditoria']); ap.add_argument('--kaggle'); ap.add_argument('--descargar-kaggle',action='store_true'); ap.add_argument('--seed',type=int,default=42); args=ap.parse_args()
    if args.accion=='preparar':
        path=args.kaggle
        if args.descargar_kaggle:
            import kagglehub
            path=kagglehub.dataset_download('faysalmiah1721758/potato-dataset')
        prepare(path,args.seed)
    else: approve_audit()
