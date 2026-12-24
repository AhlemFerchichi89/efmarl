// Google Earth Engine (Code Editor) script that rebuilds the study-area maps
// (Fig. 4 / the maps in the e-mailed screenshots): permanent water (JRC Global
// Surface Water, blue), satellite-detected flooded zone (red), control point
// (yellow) and dams (black).
//  - Rur 2021 and Periyar 2018: Sentinel-1 GRD (VV) change detection, 10 m
//  - Cumberland 2010: MODIS-based Global Flood Database (250 m)
// Coordinates of dams / gauges are approximate: check them against GRanD and
// the gauge metadata before publication.
var CASE = 'rur';            // 'rur' | 'periyar' | 'cumberland'

var cases = {
  rur: {
    title: 'Rur River, July 2021', aoi: ee.Geometry.Rectangle([5.9, 50.45, 6.7, 51.30]),
    pre: ['2021-06-20', '2021-07-10'], post: ['2021-07-14', '2021-07-20'],
    dams: [[6.4197, 50.6026, 'Urft Dam'], [6.4449, 50.6372, 'Schwammenauel Dam']],
    control: [6.36, 50.92, 'Downstream Rur gauge']},
  periyar: {
    title: 'Periyar River, August 2018', aoi: ee.Geometry.Rectangle([76.15, 9.35, 77.35, 10.45]),
    pre: ['2018-07-01', '2018-08-05'], post: ['2018-08-15', '2018-08-22'],
    dams: [[77.1441, 9.5285, 'Mullaperiyar Dam'], [76.9763, 9.8432, 'Idukki Dam'],
           [76.7064, 10.2214, 'Idamalayar Dam']],
    control: [76.47, 10.18, 'CWC Neeleswaram']},
  cumberland: {
    title: 'Cumberland River, May 2010', aoi: ee.Geometry.Rectangle([-87.15, 35.85, -85.55, 36.55]),
    gfd: ['2010-04-28', '2010-05-15'],
    dams: [[-85.9441, 36.2903, 'Cordell Hull Dam'], [-86.6553, 36.2964, 'Old Hickory Dam'],
           [-86.6197, 36.1569, 'J. Percy Priest Dam']],
    control: [-86.7781, 36.1683, 'USGS 03431500 (Nashville)']}
};
var c = cases[CASE];
Map.centerObject(c.aoi, 10);

// ---------------------------------------------------------------- permanent water
var gsw = ee.Image('JRC/GSW1_4/GlobalSurfaceWater');
var permanent = gsw.select('occurrence').gte(75).selfMask().clip(c.aoi);
Map.addLayer(permanent, {palette: ['1E88E5']}, 'Permanent water (river and reservoirs)');

// ---------------------------------------------------------------- flooded zone
var flooded;
if (CASE === 'cumberland') {
  var gfd = ee.ImageCollection('GLOBAL_FLOOD_DB/MODIS_EVENTS/V1')
      .filterDate(c.gfd[0], c.gfd[1]).filterBounds(c.aoi);
  print('Global Flood Database events', gfd.aggregate_array('dfo_id'));
  flooded = gfd.select('flooded').max().selfMask();
} else {
  var s1 = ee.ImageCollection('COPERNICUS/S1_GRD')
      .filter(ee.Filter.eq('instrumentMode', 'IW'))
      .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
      .filterBounds(c.aoi).select('VV');
  var smooth = function (img) { return img.focal_median(30, 'circle', 'meters'); };
  var pre = smooth(s1.filterDate(c.pre[0], c.pre[1]).median());
  var post = smooth(s1.filterDate(c.post[0], c.post[1]).min());
  var diff = post.subtract(pre);
  var slope = ee.Terrain.slope(ee.Image('USGS/SRTMGL1_003'));
  flooded = diff.lt(-3).and(post.lt(-16))          // backscatter drop and dark water surface
      .and(slope.lt(5))                            // remove steep terrain / radar shadow
      .and(gsw.select('occurrence').unmask(0).lt(10)) // exclude permanent water
      .selfMask()
      .reduceNeighborhood(ee.Reducer.count(), ee.Kernel.square(1)).gte(4).selfMask(); // speckle
}
flooded = flooded.clip(c.aoi);
Map.addLayer(flooded, {palette: ['E53935']}, 'Flooded zone');

// ---------------------------------------------------------------- points
var dams = ee.FeatureCollection(c.dams.map(function (d) {
  return ee.Feature(ee.Geometry.Point([d[0], d[1]]), {name: d[2]}); }));
Map.addLayer(dams.style({color: 'FFFFFF', fillColor: '000000', pointSize: 6, width: 2}), {}, 'Dams');
var cp = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([c.control[0], c.control[1]]), {name: c.control[2]})]);
Map.addLayer(cp.style({color: '000000', fillColor: 'FDD835', pointSize: 9, width: 2}), {}, 'Control point');

// ---------------------------------------------------------------- legend
var legend = ui.Panel({style: {position: 'bottom-left', padding: '8px 12px'}});
legend.add(ui.Label(c.title, {fontWeight: 'bold'}));
[['1E88E5', 'Permanent water (river and reservoirs)'], ['E53935', 'Flooded zone'],
 ['FDD835', 'Control point (' + c.control[2] + ')'], ['000000', 'Dams']].forEach(function (r) {
  legend.add(ui.Panel([ui.Label('', {backgroundColor: '#' + r[0], padding: '8px', margin: '0 6px 4px 0'}),
                       ui.Label(r[1], {margin: '0 0 4px 0'})], ui.Panel.Layout.Flow('horizontal')));
});
Map.add(legend);

// ---------------------------------------------------------------- exports (vector + area)
var area = flooded.multiply(ee.Image.pixelArea()).reduceRegion({
  reducer: ee.Reducer.sum(), geometry: c.aoi, scale: CASE === 'cumberland' ? 250 : 20, maxPixels: 1e10});
print('Flooded area (km2)', ee.Number(area.values().get(0)).divide(1e6));
Export.image.toDrive({image: flooded.unmask(0).byte(), description: CASE + '_flooded',
                      region: c.aoi, scale: CASE === 'cumberland' ? 250 : 10, maxPixels: 1e10});
