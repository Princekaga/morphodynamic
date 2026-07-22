# =============================================================================
# River water/sand segmentation — CNN training (v3, MULTI-YEAR)
# Runs in Google Colab. Trains on ALL exported years (2018-2025).
#
# - Auto-discovers every {river}_feat_{year}.tif in the Drive folder.
# - Trains on rivers across ALL their years; holds out ONE river (all its
#   years) for validation — a true generalization test.
# - Dice + Focal loss (not manual class weights — those backfired in v1).
# - 3 classes: water / sand / other (island merged into sand — too rare to learn).
# - Boundary-tolerant IoU: plain IoU is unfairly harsh on thin sand ribbons.
#
# THE REAL TEST IS STILL VISUAL: download the saved prediction and overlay
# on satellite. Report the picture to stakeholders, not just the IoU.
# =============================================================================

# ----- COLAB SETUP (run first, in a Colab cell) -----------------------------
#   !pip -q install segmentation-models-pytorch rasterio scipy
#   from google.colab import drive; drive.mount('/content/drive')

import os, glob, re, random, numpy as np
import rasterio
from rasterio.merge import merge as rio_merge
from scipy.ndimage import binary_dilation
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.losses import DiceLoss, FocalLoss

# ============================ CONFIG =========================================
DRIVE_DATA = '/content/drive/MyDrive/river_cnn_data'   # where GEE exported to
ALL_RIVERS = ['mp_demo', 'chambal_kota', 'yamuna_agra', 'ganga_patna',
              'brahmaputra_tezpur', 'kosi_bihar', 'godavari_raj', 'mahanadi_odisha']
VAL_RIVER  = 'ganga_patna'          # held out (all its years) for validation
VAL_VIS_YEAR = 2022                 # year used for per-epoch val + saved picture

# feature band order — MUST match the GEE export exactly (16 bands):
BAND_ORDER = ['B2p','B3p','B4p','B8p','B11p','B2q','B3q','B4q','B8q','B11q',
              'mndwi_post','mndwi_pre','mndwi_ann','ndvi_post','ndvi_pre','occ']
N_BANDS  = len(BAND_ORDER)          # 16
N_CLASS  = 3
CLASS_NAMES = ['water','sand','other']
REMAP = np.array([0,1,1,2], dtype=np.int64)   # raw export 0 water,1 sand,2 island,3 other -> 0,1,1,2

PATCH, STRIDE = 128, 96
BATCH, EPOCHS, LR = 16, 40, 3e-4
MIN_CONF_FRAC = 0.02
IGNORE = 255
TOL_PX = 2
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
SEED = 7
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# ======================= DISCOVER + READ TILES ===============================
def _read_prefix(prefix):
    files = sorted(glob.glob(prefix + '*.tif'))
    if not files: return None, None
    if len(files) == 1:
        with rasterio.open(files[0]) as src:
            return src.read().astype(np.float32), src.profile
    srcs=[rasterio.open(f) for f in files]
    arr,transform = rio_merge(srcs)
    prof=srcs[0].profile; prof.update(height=arr.shape[1],width=arr.shape[2],transform=transform)
    for s in srcs: s.close()
    return arr.astype(np.float32), prof

def discover():
    scenes={}
    for f in glob.glob(os.path.join(DRIVE_DATA,'*_feat_*.tif')):
        m=re.search(r'(.+)_feat_(\d{4})', os.path.basename(f))
        if not m: continue
        river,year=m.group(1),int(m.group(2))
        if river in ALL_RIVERS: scenes[(river,year)]=True
    return sorted(scenes.keys())

def load_scene(river,year):
    feat,prof=_read_prefix(os.path.join(DRIVE_DATA,f'{river}_feat_{year}'))
    lc,_    =_read_prefix(os.path.join(DRIVE_DATA,f'{river}_labelconf_{year}'))
    if feat is None or lc is None: return None
    if feat.shape[0]!=N_BANDS: return None
    label=REMAP[lc[0].astype(np.int64).clip(0,3)]
    conf =lc[1].astype(np.uint8)
    feat =np.nan_to_num(feat,nan=0.0,posinf=0.0,neginf=0.0)
    return feat,label,conf,prof

print('Discovering scenes...')
KEYS = discover()
DATA = {}
for (r,y) in KEYS:
    s=load_scene(r,y)
    if s is not None: DATA[(r,y)]=s
print(f'loaded {len(DATA)} river-year scenes')
train_keys=[k for k in DATA if k[0]!=VAL_RIVER]
val_keys  =[k for k in DATA if k[0]==VAL_RIVER]
print('train scenes:',len(train_keys),' val scenes(',VAL_RIVER,'):',len(val_keys))

# ============= NORMALIZATION (incremental, TRAIN scenes only) ================
_sum=np.zeros(N_BANDS); _sq=np.zeros(N_BANDS); _n=0
for k in train_keys:
    f=DATA[k][0].reshape(N_BANDS,-1)
    _sum+=f.sum(1); _sq+=(f**2).sum(1); _n+=f.shape[1]
MEAN=(_sum/_n).astype(np.float32)
STD =(np.sqrt(np.maximum(_sq/_n-(_sum/_n)**2,1e-12))+1e-6).astype(np.float32)
def normalize(feat): return (feat-MEAN[:,None,None])/STD[:,None,None]

counts=np.zeros(N_CLASS)
for k in train_keys:
    _,l,c,_=DATA[k]
    for cl in range(N_CLASS): counts[cl]+=int(((l==cl)&(c==1)).sum())
print('train class freq:',dict(zip(CLASS_NAMES,np.round(counts/counts.sum(),4))))

# ======================= PATCH DATASET =======================================
def make_patches(key):
    _,_,conf,_=DATA[key]; H,W=conf.shape; out=[]
    for y in range(0,max(1,H-PATCH+1),STRIDE):
        for x in range(0,max(1,W-PATCH+1),STRIDE):
            c=conf[y:y+PATCH,x:x+PATCH]
            if c.shape!=(PATCH,PATCH): continue
            if c.mean()<MIN_CONF_FRAC: continue
            out.append((key,y,x))
    return out

class RiverPatches(Dataset):
    def __init__(self,keys):
        self.items=[]
        for k in keys: self.items+=make_patches(k)
    def __len__(self): return len(self.items)
    def __getitem__(self,i):
        key,y,x=self.items[i]; feat,label,conf,_=DATA[key]
        f=normalize(feat)[:,y:y+PATCH,x:x+PATCH].copy()
        l=label[y:y+PATCH,x:x+PATCH].copy(); c=conf[y:y+PATCH,x:x+PATCH].copy()
        tgt=np.where(c==1,l,IGNORE).astype(np.int64)
        if random.random()<0.5: f=f[:,:,::-1].copy(); tgt=tgt[:,::-1].copy()
        if random.random()<0.5: f=f[:,::-1,:].copy(); tgt=tgt[::-1,:].copy()
        k=random.randint(0,3)
        if k: f=np.rot90(f,k,axes=(1,2)).copy(); tgt=np.rot90(tgt,k).copy()
        return torch.from_numpy(f),torch.from_numpy(tgt)

train_ds=RiverPatches(train_keys)
print(f'train patches: {len(train_ds)}')
train_dl=DataLoader(train_ds,batch_size=BATCH,shuffle=True,num_workers=2,drop_last=True)

# ============================ MODEL + LOSS ===================================
model=smp.DeepLabV3Plus('resnet34',encoder_weights='imagenet',
                        in_channels=N_BANDS,classes=N_CLASS).to(DEVICE)
opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=1e-4)
sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS)
dice=DiceLoss(mode='multiclass',ignore_index=IGNORE)
focal=FocalLoss(mode='multiclass',ignore_index=IGNORE)
def criterion(logits,target): return dice(logits,target)+focal(logits,target)

# ======================= FULL-SCENE PREDICTION ===============================
@torch.no_grad()
def predict_full(key):
    feat,label,conf,prof=DATA[key]; f=normalize(feat); _,H,W=f.shape
    logits=np.zeros((N_CLASS,H,W),np.float32); cover=np.zeros((H,W),np.float32)
    model.eval()
    for y in range(0,max(1,H-PATCH+1),STRIDE):
        for x in range(0,max(1,W-PATCH+1),STRIDE):
            if y+PATCH>H or x+PATCH>W: continue
            t=torch.from_numpy(f[:,y:y+PATCH,x:x+PATCH][None]).to(DEVICE)
            logits[:,y:y+PATCH,x:x+PATCH]+=model(t)[0].cpu().numpy()
            cover[y:y+PATCH,x:x+PATCH]+=1
    cover[cover==0]=1
    return (logits/cover).argmax(0).astype(np.uint8),label,conf,prof

def tolerant_iou(pred,label,tol=TOL_PX):
    st=np.ones((2*tol+1,2*tol+1),bool); ious=[]
    for k in range(N_CLASS):
        p=(pred==k); g=(label==k)
        if not p.any() and not g.any(): ious.append(float('nan')); continue
        pg=binary_dilation(g,st); dp=binary_dilation(p,st)
        inter=(p&pg).sum(); union=p.sum()+g.sum()-(g&dp).sum()
        ious.append(float(inter)/float(max(union,1)))
    return ious

vis_key=(VAL_RIVER,VAL_VIS_YEAR) if (VAL_RIVER,VAL_VIS_YEAR) in DATA else val_keys[0]

# ============================ TRAIN LOOP =====================================
best=-1
for ep in range(1,EPOCHS+1):
    model.train(); tot=0; n=0
    for f,t in train_dl:
        f,t=f.to(DEVICE),t.to(DEVICE)
        opt.zero_grad(); loss=criterion(model(f),t); loss.backward(); opt.step()
        tot+=loss.item(); n+=1
    sched.step()
    pred,label,_,_=predict_full(vis_key)
    ious=tolerant_iou(pred,label); miou=np.nanmean(ious)
    print(f'ep{ep:02d}  loss {tot/max(n,1):.3f}  valIoU[{vis_key[0]} {vis_key[1]}] '+
          ' '.join(f'{c}:{v:.2f}' for c,v in zip(CLASS_NAMES,ious))+f'  mIoU {miou:.3f}')
    if miou>best: best=miou; torch.save(model.state_dict(),'best_river_cnn.pt')

# =============== FINAL: average IoU across ALL held-out-river years ==========
model.load_state_dict(torch.load('best_river_cnn.pt'))
print(f'\n=== FINAL — {VAL_RIVER}, averaged across all its years ===')
allv=[]
for k in sorted(val_keys):
    pred,label,_,_=predict_full(k); ious=tolerant_iou(pred,label); allv.append(ious)
    print(f'  {k[1]}: '+' '.join(f'{c}:{v:.2f}' for c,v in zip(CLASS_NAMES,ious)))
allv=np.array(allv)
mean_iou=np.nanmean(allv,axis=0)
print('  MEAN across years: '+' '.join(f'{c}:{v:.2f}' for c,v in zip(CLASS_NAMES,mean_iou))+
      f'  mIoU {np.nanmean(mean_iou):.3f}')

# ============ SAVE DEPLOYABLE BUNDLE (weights + normalization) TO DRIVE ======
# IMPORTANT: save to Drive, not /content — Colab's local disk is ephemeral and
# is wiped when the runtime disconnects. This bundle is what deploy_infer.py
# and the one-click pipeline load for inference.
BUNDLE_PATH = os.path.join(DRIVE_DATA, 'river_cnn_bundle.pt')
torch.save({'state_dict': model.state_dict(), 'mean': MEAN, 'std': STD,
            'bands': BAND_ORDER, 'classes': CLASS_NAMES}, BUNDLE_PATH)
print('saved deployable bundle ->', BUNDLE_PATH)

# ============ SAVE PREDICTION GEOTIFF (the real test) ========================
pred,label,conf,prof=predict_full(vis_key)
prof.update(count=1,dtype='uint8',nodata=255)
out=f'{vis_key[0]}_cnn_pred_{vis_key[1]}_multiyear.tif'
with rasterio.open(out,'w',**prof) as dst: dst.write(pred[None])
print('saved:',out,' (0 water,1 sand,2 other) — overlay on satellite to judge.')

# ---- to view with correct colors in Colab (grayscale export renders wrong): ----
# import matplotlib.pyplot as plt
# from matplotlib.colors import ListedColormap
# with rasterio.open(out) as src: p = src.read(1)
# cmap = ListedColormap(['#1f78ff','#ffd92f','#eeeeee'])
# disp = np.where(p==255, np.nan, p)
# plt.figure(figsize=(8,8)); plt.imshow(disp, cmap=cmap, vmin=0, vmax=2)
# plt.axis('off'); plt.colorbar(ticks=[0,1,2]); plt.show()
