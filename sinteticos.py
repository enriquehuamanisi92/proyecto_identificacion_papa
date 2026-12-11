"""CVAE condicional: genera candidatos sintéticos, nunca diagnósticos ni fotos reales."""
import argparse, math, random
import numpy as np
import pandas as pd
from PIL import Image,ImageOps
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from datos import ROOT,TASKS,checked_manifest,sha,read_csv,hashes

SIZE=128
LATENT=64
class Images(Dataset):
    def __init__(self,df,classes): self.rows=list(df.itertuples()); self.classes=classes
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        with Image.open(r.ruta) as im:
            x=np.asarray(ImageOps.exif_transpose(im).convert('RGB').resize((SIZE,SIZE)),dtype=np.float32)/255
        return torch.from_numpy(x).permute(2,0,1),self.classes.index(r.clase)

class CVAE(nn.Module):
    def __init__(self,k):
        super().__init__(); self.k=k
        self.enc=nn.Sequential(nn.Conv2d(3+k,32,4,2,1),nn.ReLU(),nn.Conv2d(32,64,4,2,1),nn.ReLU(),nn.Conv2d(64,128,4,2,1),nn.ReLU(),nn.Conv2d(128,128,4,2,1),nn.ReLU(),nn.Flatten())
        self.mu=nn.Linear(8192,LATENT); self.logvar=nn.Linear(8192,LATENT)
        self.fc=nn.Linear(LATENT+k,8192)
        self.dec=nn.Sequential(nn.Unflatten(1,(128,8,8)),nn.ConvTranspose2d(128,128,4,2,1),nn.ReLU(),nn.ConvTranspose2d(128,64,4,2,1),nn.ReLU(),nn.ConvTranspose2d(64,32,4,2,1),nn.ReLU(),nn.ConvTranspose2d(32,3,4,2,1),nn.Sigmoid())
    def cond(self,y): return nn.functional.one_hot(y,self.k).float()
    def decode(self,z,y): return self.dec(self.fc(torch.cat([z,self.cond(y)],1)))
    def forward(self,x,y):
        c=self.cond(y)[:,:,None,None].expand(-1,-1,SIZE,SIZE)
        h=self.enc(torch.cat([x,c],1)); mu=self.mu(h); lv=self.logvar(h).clamp(-12,12)
        return self.decode(mu+torch.randn_like(mu)*torch.exp(.5*lv),y),mu,lv

def generate(task,epochs=30,ratio=1.,seed=42,batch=16,scope='ampliado'):
    if not 0<ratio<=5: raise ValueError('ratio de generación entre 0 y 5')
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    df=checked_manifest(); tr=df[(df.tarea==task)&(df.split=='train')].copy()
    classes=[c for c in TASKS[task] if c in set(tr.clase)]
    if scope=='base':
        if task!='hojas': raise ValueError('base solo para hojas')
        classes=TASKS['hojas'][:3]; tr=tr[tr.clase.isin(classes)]
    if len(classes)<2 or set(tr.clase)!=set(classes): raise ValueError('Se requieren al menos dos clases disponibles')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=CVAE(len(classes)).to(device); opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    dl=DataLoader(Images(tr,classes),batch_size=batch,shuffle=True)
    folder=ROOT/'datos'/'sinteticos'/f'{task}_{scope}'; folder.mkdir(parents=True,exist_ok=True)
    if (folder/'revision.csv').exists(): raise ValueError('Ya hay generación: archive carpeta previa antes de regenerar')
    history=[]
    for ep in range(epochs):
        model.train(); total=0
        for x,y in dl:
            x,y=x.to(device),y.to(device); rec,mu,lv=model(x,y)
            reconstruction=nn.functional.l1_loss(rec,x); kl=-.5*(1+lv-mu.square()-lv.exp()).mean()
            loss=reconstruction+.002*kl; opt.zero_grad(); loss.backward(); opt.step(); total+=loss.item()*len(x)
        history.append(total/len(tr)); print(f'CVAE {ep+1}/{epochs}: {history[-1]:.5f}')
    manifest_hash=sha(ROOT/'particiones'/'manifest.csv')
    torch.save({'state_dict':model.state_dict(),'classes':classes,'seed':seed,'manifest_sha256':manifest_hash,'size':SIZE},folder/'cvae.pt')
    pd.DataFrame({'epoca':range(1,epochs+1),'loss':history}).to_csv(folder/'loss.csv',index=False)
    rows=[]; model.eval(); known=set(df.pixel_hash)
    with torch.no_grad():
        for k,c in enumerate(classes):
            n=math.ceil((tr.clase==c).sum()*ratio)
            for start in range(0,n,batch):
                m=min(batch,n-start); y=torch.full((m,),k,device=device,dtype=torch.long)
                imgs=model.decode(torch.randn(m,LATENT,device=device),y).cpu().permute(0,2,3,1).numpy()
                for j,img in enumerate(imgs):
                    p=folder/f'{c}_{start+j:05d}.png'; Image.fromarray((img*255).round().astype('uint8')).save(p)
                    pix,_=hashes(p)
                    if pix in known: continue
                    known.add(pix)
                    rows.append(dict(ruta=str(p.relative_to(ROOT)),tarea=task,clase=c,origen='sintetico',split='train',generador='CVAE_128',seed=seed,manifest_sha256=manifest_hash,sha256=sha(p),estado='pendiente',revisor='',comentario=''))
    pd.DataFrame(rows,columns=['ruta','tarea','clase','origen','split','generador','seed','manifest_sha256','sha256','estado','revisor','comentario']).to_csv(folder/'revision.csv',index=False)
    print(f'{len(rows)} candidatos. Revisar imágenes antes de aprobar; el CVAE puede producir artefactos o lesiones irreales.')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--tarea',choices=TASKS,default='hojas'); p.add_argument('--scope',choices=['base','ampliado'],default='ampliado'); p.add_argument('--epochs',type=int,default=30); p.add_argument('--ratio',type=float,default=1.); p.add_argument('--seed',type=int,default=42); p.add_argument('--batch',type=int,default=16); a=p.parse_args(); generate(a.tarea,a.epochs,a.ratio,a.seed,a.batch,a.scope)
