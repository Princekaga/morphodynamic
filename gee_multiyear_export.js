// ===== CNN training-data export — multi-year, sand-fix, 8 rivers =====
// Produces the feature stack + weak-label/confidence GeoTIFFs used to train
// the DeepLabv3+ CNN. Run this ONCE per project (or after adding rivers/years) —
// exports are batch server-side tasks, not interactive, so they don't burn
// interactive-map compute quota. Comment out any Map.* calls before running
// at scale (they are not used in this file, but avoid adding them here).

var AOIS = {
  mp_demo: ee.Geometry.Polygon([[
    [76.20851,25.62369],[76.21291,25.62476],[76.22120,25.62061],[76.23230,25.61668],
    [76.24179,25.61608],[76.24839,25.61991],[76.25099,25.63374],[76.25011,25.64114],
    [76.24904,25.64860],[76.24593,25.65535],[76.23657,25.65532],[76.23586,25.64066],
    [76.22878,25.63974],[76.22052,25.64378],[76.20395,25.63689],[76.20851,25.62369]]]),
  ganga_patna:  ee.Geometry.Rectangle([85.09, 25.62, 85.16, 25.69]),
  chambal_kota: ee.Geometry.Rectangle([75.82, 25.15, 75.90, 25.21]),
  yamuna_agra:  ee.Geometry.Rectangle([78.00, 27.16, 78.08, 27.22]),
  brahmaputra_tezpur: ee.Geometry.Rectangle([92.80, 26.55, 92.95, 26.70]),
  kosi_bihar:         ee.Geometry.Rectangle([86.90, 25.85, 87.05, 26.00]),
  godavari_raj:       ee.Geometry.Rectangle([81.72, 16.95, 81.87, 17.08]),
  mahanadi_odisha:    ee.Geometry.Rectangle([84.30, 20.28, 84.45, 20.42])
};
var T=0.20, OCC=0.20, BUF=300;

function maskScale(i){var s=i.select('SCL');
  return i.updateMask(s.neq(3).and(s.neq(8)).and(s.neq(9)).and(s.neq(10))).divide(10000);}
function coll(aoi,a,b){return ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(aoi).filterDate(a,b).filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE',60)).map(maskScale);}
function ndvi(i){return i.normalizedDifference(['B8','B4']);}
function mndwi(i){return i.normalizedDifference(['B3','B11']).rename('MNDWI');}

function otsu(h){
  var c=ee.Array(ee.Dictionary(h).get('histogram')),m=ee.Array(ee.Dictionary(h).get('bucketMeans'));
  var n=m.length().get([0]),tot=c.reduce(ee.Reducer.sum(),[0]).get([0]);
  var sum=m.multiply(c).reduce(ee.Reducer.sum(),[0]).get([0]),mean=sum.divide(tot);
  var bss=ee.List.sequence(1,n).map(function(i){var ac=c.slice(0,0,i),aC=ac.reduce(ee.Reducer.sum(),[0]).get([0]);
    var aM=m.slice(0,0,i).multiply(ac).reduce(ee.Reducer.sum(),[0]).get([0]).divide(aC);
    var bC=tot.subtract(aC),bM=sum.subtract(aC.multiply(aM)).divide(bC);
    return aC.multiply(aM.subtract(mean).pow(2)).add(bC.multiply(bM.subtract(mean).pow(2)));});
  return m.sort(ee.Array(bss)).get([-1]);}

function dynThr(mI,aoi){var seed=mI.gt(0).rename('seed');
  var edges=ee.Algorithms.CannyEdgeDetector({image:seed,threshold:0.5,sigma:1});
  var shore=edges.focalMax({radius:60,units:'meters'});
  return ee.Number(otsu(mI.updateMask(shore).reduceRegion({reducer:ee.Reducer.histogram(255,0.01),
    geometry:aoi,scale:30,maxPixels:1e9,bestEffort:true}).get('MNDWI')));}

// ---- teacher classifier: returns weak-label masks + 16-band feature stack ----
function teach(tag,year){
  var aoi=AOIS[tag], aoiBuf=aoi.buffer(BUF);
  var pre =coll(aoiBuf,year+'-04-01',year+'-06-10').median().clip(aoiBuf);
  var post=coll(aoiBuf,year+'-11-01',year+'-12-01').median().clip(aoiBuf);
  var yc=coll(aoiBuf,year+'-01-01',(year+1)+'-01-01');
  var medM=yc.map(function(i){return mndwi(i)}).median().rename('mndwi_ann');
  var thr=dynThr(medM.rename('MNDWI'),aoi);
  var occ=yc.map(function(i){return mndwi(i).gt(thr)}).mean().unmask(0).rename('occ');
  var wRaw=mndwi(post).gt(thr);
  var wCl=wRaw.focalMax({radius:20,units:'meters',kernelType:'circle'})
              .focalMin({radius:20,units:'meters',kernelType:'circle'});
  var water=wCl.and(wCl.connectedPixelCount(256,true).gte(30)).unmask(0).rename('water');
  var beltRaw=occ.gt(OCC).or(water).unmask(0)
    .focalMax({radius:60,units:'meters',kernelType:'circle'})
    .focalMin({radius:60,units:'meters',kernelType:'circle'});
  var belt=beltRaw.and(beltRaw.connectedPixelCount(200,true).gte(100));
  var inCh=belt.and(water.not());
  var built=ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1').filterBounds(aoiBuf)
    .filterDate(year+'-11-01',year+'-12-01').select('label').reduce(ee.Reducer.mode()).eq(6).unmask(0);
  var veg=ndvi(pre).gte(T).and(ndvi(post).gte(T));
  var island=inCh.and(veg).and(built.not()).rename('island');
  var sand  =inCh.and(island.not()).and(built.not()).rename('sand');

  // feature stack (16 bands): the multi-temporal signal is the project's edge
  var feat=post.select(['B2','B3','B4','B8','B11'],['B2p','B3p','B4p','B8p','B11p'])
    .addBands(pre.select(['B2','B3','B4','B8','B11'],['B2q','B3q','B4q','B8q','B11q']))
    .addBands(mndwi(post).rename('mndwi_post')).addBands(mndwi(pre).rename('mndwi_pre'))
    .addBands(medM).addBands(ndvi(post).rename('ndvi_post')).addBands(ndvi(pre).rename('ndvi_pre'))
    .addBands(occ);
  return {aoi:aoi,aoiBuf:aoiBuf,thr:thr,occ:occ,water:water,sand:sand,island:island,
          belt:belt,medM:medM,feat:feat};
}

// Band order (record for Python / CNN training):
// 0 B2p 1 B3p 2 B4p 3 B8p 4 B11p | 5 B2q 6 B3q 7 B4q 8 B8q 9 B11q |
// 10 mndwi_post 11 mndwi_pre 12 mndwi_ann | 13 ndvi_post 14 ndvi_pre | 15 occ

function coreE(m,r){return m.focalMin({radius:r,units:'meters',kernelType:'circle'});}

// ============ EXPORT: 8 rivers x 8 years, sand-fix applied ============
var EXPORT_SITES = {
  mp_demo:'EPSG:32643', chambal_kota:'EPSG:32643',
  yamuna_agra:'EPSG:32644', ganga_patna:'EPSG:32645',
  brahmaputra_tezpur:'EPSG:32646', kosi_bihar:'EPSG:32645',
  godavari_raj:'EPSG:32644', mahanadi_odisha:'EPSG:32645'
};
var EXP_YEARS = [2018,2019,2020,2021,2022,2023,2024,2025];
// NOTE: some early river-years may have no clear imagery (empty S2 collection) —
// e.g. brahmaputra_tezpur/godavari_raj 2018 failed with a "no band B8" error in
// practice. This is a real data gap, not a bug — the trainer tolerates missing
// river-years (it globs whatever exists in Drive), so failed tasks can be ignored.

EXP_YEARS.forEach(function(EXP_YEAR){
  Object.keys(EXPORT_SITES).forEach(function(SITE){
    var crs = EXPORT_SITES[SITE];
    var t = teach(SITE, EXP_YEAR);

    var built = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1').filterBounds(t.aoiBuf)
      .filterDate(EXP_YEAR+'-11-01',EXP_YEAR+'-12-01').select('label')
      .reduce(ee.Reducer.mode()).eq(6).unmask(0);

    var label = ee.Image(3).where(t.sand,1).where(t.island,2).where(t.water,0)
      .where(t.belt.not(),3).rename('class').uint8().clip(t.aoi);

    // sand eroded only 10m (thin ribbon) vs water 20m — fixes sand-label starvation
    // (an earlier version eroded sand 20m like water, which nearly deleted the thin
    // sand ribbon as a training label and caused the CNN to under-predict sand).
    var conf = coreE(t.water.and(t.occ.gt(0.5)),20)
      .or(t.sand.focalMin({radius:10,units:'meters',kernelType:'circle'}))
      .or(coreE(t.island,20))
      .or(built.and(t.belt.not())).rename('conf').uint8().clip(t.aoi);

    var feat = t.feat.toFloat().clip(t.aoi);

    Export.image.toDrive({image:feat, description:SITE+'_feat_'+EXP_YEAR,
      folder:'river_cnn_data', fileNamePrefix:SITE+'_feat_'+EXP_YEAR,
      region:t.aoi, scale:10, crs:crs, maxPixels:1e13});
    Export.image.toDrive({image:label.addBands(conf), description:SITE+'_labelconf_'+EXP_YEAR,
      folder:'river_cnn_data', fileNamePrefix:SITE+'_labelconf_'+EXP_YEAR,
      region:t.aoi, scale:10, crs:crs, maxPixels:1e13});
    print(SITE, EXP_YEAR, 'queued');
  });
});
