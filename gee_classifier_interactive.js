// ===== River classification — occurrence belt + connectivity gate + buffer-clip =====
// Interactive classifier for visual inspection / testing on the GEE map.
// Validated on 5 contrasting river types with zero per-site tuning.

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
var T   = 0.20;     // bare vs vegetated NDVI split (fixed, region-independent)
var OCC = 0.20;     // belt = water in >=20% of clear yearly observations (global)
var BUF = 300;      // compute buffer (m); fills edge artifacts with real neighbour data

function maskScale(i){var s=i.select('SCL');
  return i.updateMask(s.neq(3).and(s.neq(8)).and(s.neq(9)).and(s.neq(10))).divide(10000);}
function coll(aoi,a,b){
  return ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(aoi)
    .filterDate(a,b).filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE',60)).map(maskScale);}
function ndvi(i){return i.normalizedDifference(['B8','B4']);}
function mndwi(i){return i.normalizedDifference(['B3','B11']).rename('MNDWI');}

function otsu(h){
  var c=ee.Array(ee.Dictionary(h).get('histogram')),m=ee.Array(ee.Dictionary(h).get('bucketMeans'));
  var n=m.length().get([0]),tot=c.reduce(ee.Reducer.sum(),[0]).get([0]);
  var sum=m.multiply(c).reduce(ee.Reducer.sum(),[0]).get([0]),mean=sum.divide(tot);
  var bss=ee.List.sequence(1,n).map(function(i){
    var ac=c.slice(0,0,i),aC=ac.reduce(ee.Reducer.sum(),[0]).get([0]);
    var aM=m.slice(0,0,i).multiply(ac).reduce(ee.Reducer.sum(),[0]).get([0]).divide(aC);
    var bC=tot.subtract(aC),bM=sum.subtract(aC.multiply(aM)).divide(bC);
    return aC.multiply(aM.subtract(mean).pow(2)).add(bC.multiply(bM.subtract(mean).pow(2)));});
  return m.sort(ee.Array(bss)).get([-1]);}

// Edge-localized Otsu: histogram drawn only from a band around candidate shorelines,
// so the water/land valley is found even when water is a small fraction of the tile.
// Histogram region = TRUE aoi (threshold derived from the deliverable scene, not padding).
function dynamicWaterThreshold(mndwiImg, aoiTrue){
  var seed  = mndwiImg.gt(0).rename('seed');
  var edges = ee.Algorithms.CannyEdgeDetector({image:seed, threshold:0.5, sigma:1});
  var shore = edges.focalMax({radius:60, units:'meters'});
  var hist  = mndwiImg.updateMask(shore).reduceRegion({
    reducer:ee.Reducer.histogram(255,0.01), geometry:aoiTrue, scale:30, maxPixels:1e9, bestEffort:true
  }).get('MNDWI');
  return ee.Number(otsu(hist));
}

function run(tag,year){
  var aoi    = AOIS[tag];          // deliverable geometry — output + areas
  var aoiBuf = aoi.buffer(BUF);    // ALL spatial computation footprint

  var pre  = coll(aoiBuf,year+'-04-01',year+'-06-10').median().clip(aoiBuf);
  var post = coll(aoiBuf,year+'-11-01',year+'-12-01').median().clip(aoiBuf);
  var yearColl = coll(aoiBuf, year+'-01-01', (year+1)+'-01-01');

  // threshold: edge-localized, histogram from TRUE aoi
  var medMNDWI = yearColl.map(function(i){return mndwi(i)}).median();
  var thr = dynamicWaterThreshold(medMNDWI, aoi);

  // occurrence over buffered footprint
  var occ = yearColl.map(function(i){ return mndwi(i).gt(thr) }).mean().unmask(0).rename('occ');

  // this year's channel (post-monsoon), de-speckled with gap-bridging
  var wRaw = mndwi(post).gt(thr);
  var wClose = wRaw.focalMax({radius:20,units:'meters',kernelType:'circle'})
                   .focalMin({radius:20,units:'meters',kernelType:'circle'});
  var water = wClose.and(wClose.connectedPixelCount(256,true).gte(30)).unmask(0).rename('water');

  // ---- BELT: raw occurrence/water envelope, lightly closed ----
  var beltRaw = occ.gt(OCC).or(water).unmask(0)
                  .focalMax({radius:60,units:'meters',kernelType:'circle'})
                  .focalMin({radius:60,units:'meters',kernelType:'circle'});

  // ---- CONNECTIVITY GATE (cheap): drop small detached belt components ----
  // The river belt is one large connected blob; urban noise is scattered specks.
  var beltCC = beltRaw.connectedPixelCount(200, true);
  var belt   = beltRaw.and(beltCC.gte(100));   // keep only substantial components
  var inChannel = belt.and(water.not());

  var built=ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1').filterBounds(aoiBuf)
    .filterDate(year+'-11-01',year+'-12-01').select('label').reduce(ee.Reducer.mode()).eq(6).unmask(0);

  var vegPersist = ndvi(pre).gte(T).and(ndvi(post).gte(T));
  var island = inChannel.and(vegPersist).and(built.not()).rename('island');
  var sand   = inChannel.and(island.not()).and(built.not()).rename('sand');

  // ---- clip everything to TRUE aoi for display / area / export ----
  water=water.clip(aoi); island=island.clip(aoi); sand=sand.clip(aoi);
  belt=belt.clip(aoi); var beltRawC=beltRaw.clip(aoi); occ=occ.clip(aoi);

  var px=ee.Image.pixelArea();
  function km2(x){return ee.Number(x.multiply(px).reduceRegion({reducer:ee.Reducer.sum(),
    geometry:aoi,scale:30,maxPixels:1e9,bestEffort:true,tileScale:4}).values().get(0)).divide(1e6);}

  print(tag+' '+year,'| scenes:',yearColl.size(),'| THRESHOLD:',thr,
        '| water:',km2(water),'| sand:',km2(sand),'| island:',km2(island));
  print('  water frac of AOI:', ee.Number(km2(water)).multiply(1e6).divide(aoi.area()));
  print('  belt km2  raw -> connected:', km2(beltRawC), '->', km2(belt));

  Map.centerObject(aoi,13);
  Map.addLayer(post,{bands:['B4','B3','B2'],min:0.03,max:0.25},tag+' RGB');
  Map.addLayer(occ,{min:0,max:1,palette:['ffffff','9ecae1','08519c']},tag+' occurrence (diag)',false);
  Map.addLayer(beltRawC.selfMask(),{palette:['cccccc']},tag+' belt RAW (diag)',false);
  Map.addLayer(belt.selfMask(),{palette:['ff00ff']},tag+' belt (diag)',false);
  Map.addLayer(water.selfMask(), {palette:['1f78ff']},tag+' water');
  Map.addLayer(island.selfMask(),{palette:['33a02c']},tag+' islands');
  Map.addLayer(sand.selfMask(),  {palette:['ffd92f']},tag+' sand');
}

// Uncomment ONE line at a time to test on the map:
run('ganga_patna', 2022);
// run('mp_demo', 2022);
// run('chambal_kota', 2022);
// run('yamuna_agra', 2022);
// run('brahmaputra_tezpur', 2022);
// run('kosi_bihar', 2022);
// run('godavari_raj', 2022);
// run('mahanadi_odisha', 2022);
