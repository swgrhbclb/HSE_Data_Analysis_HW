#!/usr/bin/env python3
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from netCDF4 import Dataset

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('filename', nargs='?', default='coords.csv')
    args = parser.parse_args()
    coords = pd.read_csv(args.filename)
    nc = Dataset("MSR-2.nc", "r")
    ozone_data = nc.variables["Average_O3_column"][:]
    lons = nc.variables["longitude"][:]
    lats = nc.variables['latitude'][:]
    results = []
    alldata = []
    for i in range(len(coords)):
        lon = coords["longitude"][i]
        lat = coords["latitude"][i]
        lon_idx = np.argmin(np.abs(lons - lon))
        lat_idx = np.argmin(np.abs(lats - lat))
        point_data = ozone_data[:, lat_idx, lon_idx]
        good_data = point_data[~np.isnan(point_data)]
        if len(good_data) > 0:
            alldata.append(good_data)
            row = [
                lon, lat,
                np.min(good_data),
                np.mean(good_data),
                np.max(good_data),
                np.percentile(good_data, 25),
                np.percentile(good_data, 50),
                np.percentile(good_data, 75)
            ]
            jan_data = point_data[::12]      ###БЕРЕМ ЯНВАРЬ
            jan_data = jan_data[~np.isnan(jan_data)]
            if len(jan_data) > 0:
                row.extend([
                    np.min(jan_data), np.mean(jan_data), np.max(jan_data),
                    np.percentile(jan_data, 25),
                    np.percentile(jan_data, 50),
                    np.percentile(jan_data, 75)
                ])
            else:
                row.extend([np.nan]*6)
            jul_data = point_data[6::12]    ###БЕРЕМ ИЮЛЬ
            jul_data = jul_data[~np.isnan(jul_data)]
            if len(jul_data) > 0:
                row.extend([
                    np.min(jul_data), np.mean(jul_data), np.max(jul_data),
                    np.percentile(jul_data, 25),
                    np.percentile(jul_data, 50),
                    np.percentile(jul_data, 75)
                ])
            else:
                row.extend([np.nan]*6)
        else:
            row = [lon, lat] + [np.nan]*20
        
        results.append(row)
    
    nc.close()
    columns = [
        'longitude', 'latitude', 'min', 'mean', 'max', 'q25', 'q50', 'q75',
        'jan_min', 'jan_mean', 'jan_max', 'jan_q25', 'jan_q50', 'jan_q75',
        'jul_min', 'jul_mean', 'jul_max', 'jul_q25', 'jul_q50', 'jul_q75'
    ]
    
    pd.DataFrame(results, columns=columns).to_csv('ozon.csv', index=False)
    if alldata:
        plt.figure(figsize=(10, 6))
        plt.boxplot(alldata)
        plt.title('Содержание озона')
        plt.xlabel('Место')
        plt.ylabel('Озон')
        plt.grid(True)
        plt.savefig('ozon.png')
        plt.close()

if __name__ == "__main__":
    main()
