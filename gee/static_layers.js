// Google Earth Engine (Code Editor) - static layers + NLDAS-2 for the three basins.
// Paste into https://code.earthengine.google.com , press Run, then in the "Tasks" tab press RUN
// on every export (they go to your Google Drive folder EFMARL_static).
//
// Exports per basin (rur, periyar, cumberland):
//   1. static_<basin>.tif   8 bands at ~90 m (MERIT resolution), float32:
//        merit_dir  (D8 flow direction: 1 E,2 SE,4 S,8 SW,16 W,32 NW,64 N,128 NE; 0/247/255 = outlet/pit/nodata)
//        merit_upa  (upstream area, km2)      merit_elv (m)      merit_wth (river width, m)
//        srtm_elev  (m)    srtm_slope (deg, from 30 m SRTM, averaged to 90 m)
//        gsw_occ    (JRC GSW occurrence, %)   worldcover (ESA WorldCover 2021 class; proxy for 2010/2018)
//   2. points_<basin>.csv   values of all bands at the dams and the control point (snap check)
//   3. landcover_<basin>.csv  WorldCover class areas (km2) in the bounding box
// Cumberland only:
//   4. nldas2_precip_cumberland_2010.csv  hourly NLDAS-2 precipitation, bbox mean (mm/h), 25 Apr - 15 May 2010
//
// Then copy the files into efmarl/data/raw/<basin>/static/ (and data/raw/cumberland/nldas2/)
// and run:  python data_prep/river_lengths.py <basin>

var FOLDER = 'EFMARL_static';
var cases = {
  rur: {bbox: [6.0, 50.45, 6.65, 51.25],
        pts: [['Urft Dam', 6.42008, 50.60333], ['Schwammenauel Dam', 6.44458, 50.63794],
              ['Control point (Rur gauge, approx.)', 6.36, 50.92]]},
  periyar: {bbox: [76.3, 9.4, 77.3, 10.4],
        pts: [['Mullaperiyar Dam', 77.1448, 9.5293], ['Idukki Dam', 76.9688, 9.8437],
              ['CWC Neeleswaram (approx.)', 76.47, 10.18]]},
  cumberland: {bbox: [-87.1, 35.9, -85.6, 36.5],
        pts: [['Cordell Hull Dam', -85.9441, 36.2922], ['Old Hickory Dam', -86.6589, 36.2919],
              ['J. Percy Priest Dam', -86.6180, 36.1553], ['USGS 03431500 Nashville', -86.7781, 36.1683]]}
};

var merit = ee.Image('MERIT/Hydro/v1_0_1');
var srtm = ee.Image('USGS/SRTMGL1_003');
var slope30 = ee.Terrain.slope(srtm);
var gsw = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('occurrence').unmask(0);
var wc = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map');
var meritProj = merit.select('upa').projection();

Object.keys(cases).forEach(function (basin) {
  var c = cases[basin];
  var aoi = ee.Geometry.Rectangle(c.bbox);

  var stack = ee.Image.cat([
    merit.select('dir').rename('merit_dir'),
    merit.select('upa').rename('merit_upa'),
    merit.select('elv').rename('merit_elv'),
    merit.select('wth').rename('merit_wth'),
    srtm.rename('srtm_elev').reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 64}).reproject(meritProj),
    slope30.rename('srtm_slope').reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 64}).reproject(meritProj),
    gsw.rename('gsw_occ').reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024}).reproject(meritProj),
    wc.rename('worldcover').reduceResolution({reducer: ee.Reducer.mode(), maxPixels: 1024}).reproject(meritProj)
  ]).toFloat().clip(aoi);

  Export.image.toDrive({image: stack, description: 'static_' + basin, folder: FOLDER,
    fileNamePrefix: 'static_' + basin, region: aoi, crs: 'EPSG:4326',
    crsTransform: [1 / 1200, 0, c.bbox[0], 0, -1 / 1200, c.bbox[3]], maxPixels: 1e9,
    formatOptions: {cloudOptimized: false}});

  var fc = ee.FeatureCollection(c.pts.map(function (p) {
    return ee.Feature(ee.Geometry.Point([p[1], p[2]]), {name: p[0]});
  }));
  // values at the point and the largest upstream area within 1 km (dam points may sit beside the channel)
  var upaMax = merit.select('upa').reduceNeighborhood(ee.Reducer.max(), ee.Kernel.circle(1000, 'meters'))
                    .rename('upa_max_1km');
  var sampled = stack.addBands(upaMax).reduceRegions({collection: fc, reducer: ee.Reducer.first(), scale: 90});
  Export.table.toDrive({collection: sampled, description: 'points_' + basin, folder: FOLDER,
    fileNamePrefix: 'points_' + basin, fileFormat: 'CSV'});

  var areas = ee.Image.pixelArea().divide(1e6).addBands(wc).reduceRegion({
    reducer: ee.Reducer.sum().group({groupField: 1, groupName: 'class'}),
    geometry: aoi, scale: 100, maxPixels: 1e10});
  var lc = ee.FeatureCollection(ee.List(areas.get('groups')).map(function (g) {
    g = ee.Dictionary(g);
    return ee.Feature(null, {class: g.get('class'), area_km2: g.get('sum')});
  }));
  Export.table.toDrive({collection: lc, description: 'landcover_' + basin, folder: FOLDER,
    fileNamePrefix: 'landcover_' + basin, fileFormat: 'CSV'});
});

// ---------------------------------------------------------------- NLDAS-2 (Cumberland)
var cumAoi = ee.Geometry.Rectangle(cases.cumberland.bbox);
var nldas = ee.ImageCollection('NASA/NLDAS/FORA0125_H002')
  .filterDate('2010-04-25', '2010-05-16').select('total_precipitation');   // kg/m2 per hour = mm/h
var series = nldas.map(function (img) {
  var v = img.reduceRegion({reducer: ee.Reducer.mean(), geometry: cumAoi, scale: 12500}).get('total_precipitation');
  return ee.Feature(null, {time_utc: img.date().format("YYYY-MM-dd'T'HH:00:00'Z'"), precip_mm_h: v});
});
Export.table.toDrive({collection: series, description: 'nldas2_precip_cumberland_2010', folder: FOLDER,
  fileNamePrefix: 'nldas2_precip_cumberland_2010', fileFormat: 'CSV', selectors: ['time_utc', 'precip_mm_h']});

print('Go to the Tasks tab and press RUN on each export (10 tasks).');
