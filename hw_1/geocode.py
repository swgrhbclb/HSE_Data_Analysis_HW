#!/usr/bin/env python3
import argparse
import pandas as pd
from geopy.geocoders import Nominatim

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('filename', nargs='?', default='locations.csv')
    args = parser.parse_args()
    df = pd.read_csv(args.filename, header=None, names=['place'])
    geolocator = Nominatim(user_agent="hw")
    def get_coords(place):
        try:
            location = geolocator.geocode(place)
            if location:
                return location.longitude, location.latitude
        except:
            return None, None
        return None, None
    df['longitude'] = df['place'].apply(lambda x: get_coords(x)[0])
    df['latitude'] = df['place'].apply(lambda x: get_coords(x)[1])
    df[['longitude', 'latitude']].to_csv('coordstask2.csv', index=False)

if __name__ == "__main__":
    main()