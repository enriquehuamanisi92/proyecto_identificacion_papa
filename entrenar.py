"""Experimentos ViT: mismo checkpoint, particiones fijas y métricas por clase."""
import argparse, math, random, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image,ImageOps
from sklearn.metrics import accuracy_score,f1_score,balanced_accuracy_score,classification_report,confusion_matrix
from datos import ROOT,TASKS,BASE,checked_manifest,sha,read_csv,hashes
CHECKPOINT='google/vit-base-patch16-224-in21k'
RATIOS={'E4':.25,'E5':.5,'E6':1.}

def select(df,task,scope,experiment,seed):
    df=df[df.tarea==task].copy()
    classes=BASE if scope=='base' else TASKS[task]
    if scope=='base' and task!='hojas': raise ValueError('base solo para hojas')
    df=df[df.clase.isin(classes)]
    realtrain=df[df.split=='train']; pub=realtrain[realtrain.origen=='publico']; own=realtrain[realtrain.origen=='campo']
    if experiment=='P0':
        train=pub; val=df[(df.split=='val')&(df.origen=='publico')]; test=df[(df.split=='test')&(df.origen=='publico')]
    else:
        val=df[(df.split=='val')&(df.origen=='campo')]; test=df[(df.split=='test')&(df.origen=='campo')]
        train={'E1':pub,'E2':own}.get(experiment,realtrain)
    for name,d in [('train',train),('val',val),('test',test)]:
        missing=set(classes)-set(d.clase)
        if missing: raise ValueError(f'{experiment} / {name}: faltan {sorted(missing)}. No se ejecuta una comparación inválida.')
    train=train.copy(); nreal=len(train)
    if experiment in RATIOS:
        folder=ROOT/'datos'/'sinteticos'/f'{task}_{scope}'
        syn=read_csv(folder/'revision.csv'); syn=syn[(syn.estado=='aprobado')&(syn.revisor.str.strip()!='')].copy()
        syn=syn[(syn.tarea==task)&(syn.origen=='sintetico')&(syn.split=='train')&(syn.manifest_sha256==sha(ROOT/'particiones'/'manifest.csv'))]
        known=set(df.pixel_hash); good=[]
        for r in syn.to_dict('records'):
            p=(ROOT/r['ruta']).resolve()
            if not p.is_relative_to(folder.resolve()) or sha(p)!=r['sha256']: raise ValueError(f'Sintético modificado o ruta inválida: {p}')
            h,_=hashes(p)
            if h in known: continue
            known.add(h); r['ruta']=str(p); good.append(r)
        if not good: raise ValueError('Sin imágenes sintéticas aprobadas y compatibles con esta partición')
        syn=pd.DataFrame(good); picked=[]
        for c in classes:
            n=math.ceil((train.clase==c).sum()*RATIOS[experiment]); pool=syn[syn.clase==c].sort_values('ruta')
            if len(pool)<n: raise ValueError(f'{c}: {len(pool)} sintéticas aprobadas, se necesitan {n}')
            picked.append(pool.sample(frac=1,random_state=seed).iloc[:n])
        train=pd.concat([train,*picked],ignore_index=True)
    return train,val,test,list(classes),nreal

class Images(Dataset):
    def __init__(self,df,classes,processor,training):
        self.rows=list(df.itertuples()); self.classes=classes; self.processor=processor; self.training=training
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        with Image.open(r.ruta) as im:
            im=ImageOps.exif_transpose(im).convert('RGB')
            if self.training:
                if random.random()<.5: im=ImageOps.mirror(im)
                im=im.rotate(random.uniform(-18,18),resample=Image.Resampling.BILINEAR)
            x=self.processor(images=im,return_tensors='pt')['pixel_values'][0]
        return x,self.classes.index(r.clase)

def evaluate(model,loader,device):
    model.eval(); actual=[]; pred=[]; prob=[]
    with torch.no_grad():
        for x,y in loader:
            p=model(pixel_values=x.to(device)).logits.float().softmax(1).cpu(); actual.extend(y.tolist()); pred.extend(p.argmax(1).tolist()); prob.extend(p.max(1).values.tolist())
    return actual,pred,prob

def train(task,scope,experiment,epochs=4,batch=16,seed=42,lr=2e-5):
    from transformers import ViTImageProcessor,ViTForImageClassification,get_linear_schedule_with_warmup
    import matplotlib.pyplot as plt
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    df=checked_manifest(); tr,va,te,classes,nreal=select(df,task,scope,experiment,seed)
    out=ROOT/'resultados'/f'{task}_{scope}_{experiment}_seed{seed}'; out.mkdir(parents=True,exist_ok=True)
    for name,d in [('train',tr),('val',va),('test',te)]: d.to_csv(out/f'{name}.csv',index=False)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('Dispositivo:',device)
    processor=ViTImageProcessor.from_pretrained(CHECKPOINT)
    model=ViTForImageClassification.from_pretrained(CHECKPOINT,num_labels=len(classes),id2label=dict(enumerate(classes)),label2id={c:i for i,c in enumerate(classes)},ignore_mismatched_sizes=True).to(device)
    generator=torch.Generator().manual_seed(seed)
    loaders=[DataLoader(Images(d,classes,processor,i==0),batch_size=batch,shuffle=i==0,generator=generator if i==0 else None) for i,d in enumerate([tr,va,te])]
    counts=np.array([(tr.clase==c).sum() for c in classes]); lossfn=nn.CrossEntropyLoss(weight=torch.tensor(len(tr)/(len(classes)*counts),dtype=torch.float32,device=device))
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01); steps=epochs*len(loaders[0]); sched=get_linear_schedule_with_warmup(opt,int(.1*steps),steps)
    amp=device.type=='cuda'; scaler=torch.amp.GradScaler('cuda',enabled=amp); best=-1; history=[]; t0=time.time()
    for ep in range(epochs):
        model.train(); total=0
        for x,y in loaders[0]:
            x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp): loss=lossfn(model(pixel_values=x).logits,y)
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); scaler.step(opt); scaler.update(); sched.step(); total+=float(loss.detach())*len(x)
        y,p,_=evaluate(model,loaders[1],device); f=f1_score(y,p,labels=list(range(len(classes))),average='macro',zero_division=0)
        row=dict(epoca=ep+1,loss=total/len(tr),val_accuracy=accuracy_score(y,p),val_f1_macro=f); history.append(row); print(row)
        if f>best:
            best=f; model.save_pretrained(out/'modelo'); processor.save_pretrained(out/'modelo')
    pd.DataFrame(history).to_csv(out/'historial.csv',index=False)
    del model,opt,scaler,sched
    if amp: torch.cuda.empty_cache()
    model=ViTForImageClassification.from_pretrained(out/'modelo').to(device); y,p,confidence=evaluate(model,loaders[2],device)
    ids=list(range(len(classes))); cm=confusion_matrix(y,p,labels=ids)
    report=classification_report(y,p,labels=ids,target_names=classes,output_dict=True,zero_division=0)
    pd.DataFrame(report).transpose().to_csv(out/'reporte_clases.csv'); pd.DataFrame(cm,index=classes,columns=classes).to_csv(out/'matriz_confusion.csv')
    predictions=te[['ruta','clase','origen','grupo']].copy(); predictions['prediccion']=[classes[i] for i in p]; predictions['confianza']=confidence; predictions.to_csv(out/'predicciones.csv',index=False)
    fig,ax=plt.subplots(figsize=(max(7,len(classes)*1.2),max(5,len(classes)))); im=ax.imshow(cm,cmap='Blues'); fig.colorbar(im,ax=ax)
    ax.set(xticks=ids,yticks=ids,xticklabels=classes,yticklabels=classes,xlabel='Predicción',ylabel='Real',title=f'{task} · {experiment}'); plt.setp(ax.get_xticklabels(),rotation=35,ha='right')
    for i in ids:
        for j in ids: ax.text(j,i,cm[i,j],ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    fig.tight_layout(); fig.savefig(out/'matriz_confusion.png',dpi=160); plt.close(fig)
    metrics=dict(tarea=task,scope=scope,experimento=experiment,seed=seed,epochs=epochs,batch=batch,lr=lr,n_real=nreal,n_sintetico=len(tr)-nreal,n_val=len(va),n_test=len(te),accuracy=accuracy_score(y,p),balanced_accuracy=balanced_accuracy_score(y,p),precision_macro=report['macro avg']['precision'],recall_macro=report['macro avg']['recall'],f1_macro=report['macro avg']['f1-score'],mejor_val_f1=best,segundos=time.time()-t0,manifest_sha256=sha(ROOT/'particiones'/'manifest.csv'),test_sha256=sha(out/'test.csv'),checkpoint=CHECKPOINT,clases=classes)
    (out/'metricas.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False),encoding='utf8'); print(metrics)
    return metrics

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--tarea',choices=TASKS,default='hojas'); p.add_argument('--scope',choices=['base','ampliado'],default='base'); p.add_argument('--experimento',choices=['P0','E1','E2','E3','E4','E5','E6'],default='P0'); p.add_argument('--epochs',type=int,default=4); p.add_argument('--batch',type=int,default=16); p.add_argument('--seed',type=int,default=42); p.add_argument('--lr',type=float,default=2e-5); a=p.parse_args(); train(a.tarea,a.scope,a.experimento,a.epochs,a.batch,a.seed,a.lr)
