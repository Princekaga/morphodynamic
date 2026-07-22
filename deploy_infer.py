# =============================================================================
# DEPLOY INFERENCE — run the trained model on an exported feature tile
# (Colab middle piece of the end-to-end pipeline)
#
# Flow:  GEE exports feature tiles -> [THIS SCRIPT] -> georeferenced prediction
#        GeoTIFF -> upload into GEE Assets -> view as native tiles.
#
# Requires the deployable bundle from training (train_river_cnn_v3_multiyear.py):
#   river_cnn_bundle.pt  (state_dict + mean + std + bands + classes)
#
# Inference uses the SAME normalization the model trained on (from the bundle) —
# this is essential; skipping it produces garbage predictions.
# =============================================================================

# ----- COLAB SETUP -----------------------------------------------------------
#   !pip -q install segmentation-models-pytorch rasterio
#   from google.colab import drive; drive.mount('/content/drive')

import os, glob, numpy as np, rasterio, torch
from rasterio.merge import merge as rio_merge
import segmentation_models_pytorch as smp

# ============================ CONFIG =========================================
DRIVE   = '/content/drive/MyDrive/river_cnn_data'
BUNDLE  = os.path.join(DRIVE, 'river_cnn_bundle.pt')
RIVER   = 'ganga_patna'      # which river's feature tile to run inference on
YEAR    = 2022
PATCH, STRIDE = 128, 96
N_BANDS, N_CLASS = 16, 3
EDGE_TRIM = 12               # px ring set to nodata; hides the tiling edge strip
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# ============================ LOAD MODEL =====================================
b = torch.load(BUNDLE, map_location=DEVICE)
MEAN = np.asarray(b['mean'], np.float32)
STD  = np.asarray(b['std'],  np.float32)
model = smp.DeepLabV3Plus('resnet34', encoder_weights=None,
                          in_channels=N_BANDS, classes=N_CLASS).to(DEVICE)
model.load_state_dict(b['state_dict']); model.eval()
print('model + normalization loaded from bundle')

# ============================ READ FEATURES ==================================
def read_prefix(prefix):
    files = sorted(glob.glob(prefix + '*.tif'))
    if not files: raise FileNotFoundError(prefix + '*.tif not found')
    if len(files) == 1:
        with rasterio.open(files[0]) as s: return s.read().astype(np.float32), s.profile
    srcs=[rasterio.open(f) for f in files]; arr,tr=rio_merge(srcs)
    prof=srcs[0].profile; prof.update(height=arr.shape[1],width=arr.shape[2],transform=tr)
    for s in srcs: s.close()
    return arr.astype(np.float32), prof

feat, prof = read_prefix(os.path.join(DRIVE, f'{RIVER}_feat_{YEAR}'))
feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
f = (feat - MEAN[:,None,None]) / STD[:,None,None]
_, H, W = f.shape
print(f'inference on {RIVER} {YEAR}  ({H}x{W})')

# ============================ TILED INFERENCE ================================
logits = np.zeros((N_CLASS, H, W), np.float32); cover = np.zeros((H, W), np.float32)
with torch.no_grad():
    for y in range(0, max(1, H-PATCH+1), STRIDE):
        for x in range(0, max(1, W-PATCH+1), STRIDE):
            if y+PATCH > H or x+PATCH > W: continue
            t = torch.from_numpy(f[:, y:y+PATCH, x:x+PATCH][None]).to(DEVICE)
            logits[:, y:y+PATCH, x:x+PATCH] += model(t)[0].cpu().numpy()
            cover[y:y+PATCH, x:x+PATCH] += 1
cover[cover == 0] = 1
pred = (logits / cover).argmax(0).astype(np.uint8)   # 0 water, 1 sand, 2 other

# trim the outer ring (tiling runs out of context at the edge -> false water strip)
if EDGE_TRIM > 0:
    pred[:EDGE_TRIM, :] = 255; pred[-EDGE_TRIM:, :] = 255
    pred[:, :EDGE_TRIM] = 255; pred[:, -EDGE_TRIM:] = 255

# ============================ WRITE GEE-READY GEOTIFF ========================
# same CRS + transform as the input feature tile -> aligns exactly in GEE
prof.update(count=1, dtype='uint8', nodata=255, compress='deflate')
out = os.path.join(DRIVE, f'{RIVER}_prediction_{YEAR}.tif')
with rasterio.open(out, 'w', **prof) as dst: dst.write(pred[None])
print('WROTE:', out)
print('Next: upload this into GEE (Assets -> New -> GeoTIFF), then display it.')

# ---- GEE display code, once uploaded as an asset ----
# var pred = ee.Image('projects/<your-project>/assets/<asset-id>');
# Map.centerObject(pred, 12);
# var valid = pred.neq(255);
# var inner = valid.focalMin({radius: 8, units: 'pixels'});  // shave residual edge
# var water = pred.eq(0).and(inner).selfMask();
# var sand  = pred.eq(1).and(inner).selfMask();
# Map.addLayer(water, {palette:['1f78ff']}, 'water', true, 0.85);
# Map.addLayer(sand,  {palette:['ffd92f']}, 'sand',  true, 0.95);
