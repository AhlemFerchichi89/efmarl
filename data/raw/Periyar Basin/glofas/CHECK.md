Run on your computer (pip install xarray netCDF4):

```python
import xarray as xr
d = xr.open_dataset("glofas_v4_reforecast_dis24_periyar_2018-08.nc")
print(dict(d.sizes))                 # expect number=11, step=10 (24..240 h), time = issue dates
print(d.time.values)                 # expect 2018-08-02, 06, 09, 13, 16, 20, 23, 27, 30
print(d.number.values, d.step.values / 3.6e12)
```
