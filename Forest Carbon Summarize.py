# -*- coding: utf-8 -*-
"""
Created on Mon Oct 20 13:26:49 2025

@author: xinyuan.wei
"""

import rasterio
import numpy as np
import geopandas as gpd
import random
from rasterio.features import geometry_mask
from shapely.geometry import shape, mapping
from shapely.ops import unary_union
from shapely.geometry import Polygon
from scipy.ndimage import binary_erosion
from rasterio import features

'''
Parameters:
        carbon_file (str): Path to the forest carbon TIFF file (unit: MgC/m²).
        threshold (float): Minimum carbon value for sampling (default = 50).
        edge_pixels (int): Inward buffer distance (in pixels) defining the edge effect zone (default = 10).
        n_samples (int): Number of random pixels to sample in each iteration (default = 100).
        n_repeat (int): Number of repeated sampling iterations (default = 100).
'''
    
def forest_carbon(carbon_file, threshold=50, edge_pixels=10, n_samples=100, n_repeat=100):
    
    # Read raster data
    with rasterio.open(carbon_file) as src:
        data = src.read(1)
        transform = src.transform
        nodata = src.nodata
        res = src.res[0]  # pixel size (m)

    # Mask invalid data
    data = np.where((data == nodata) | np.isnan(data), np.nan, data)
    valid_mask = ~np.isnan(data)
    
    # Function to sample average values
    def sample_mean_std(array, mask):
        values = array[mask & (array > threshold)]
        if len(values) < n_samples:
            raise ValueError("Not enough valid pixels above threshold for sampling.")
        results = []
        for _ in range(n_repeat):
            samples = np.random.choice(values, n_samples, replace=False)
            results.append(np.mean(samples))
        return np.mean(results), np.std(results)
    
    # Create edge and interior masks
    edge_mask = valid_mask & (~binary_erosion(valid_mask, iterations=edge_pixels))
    interior_mask = binary_erosion(valid_mask, iterations=edge_pixels)
    
    # Calculate carbon statistics
    avg_mean, avg_std = sample_mean_std(data, valid_mask)
    edge_mean, edge_std = sample_mean_std(data, edge_mask)
    interior_mean, interior_std = sample_mean_std(data, interior_mask)

    # Print results
    print(f"\n--- Forest Carbon Density Analysis ---")
    print(f"Input file: {carbon_file}")
    print(f"Threshold (MgC/m²): {threshold}")
    print(f"Edge width: {edge_pixels} pixels (~{edge_pixels * res} m)")
    print(f"Random samples per iteration: {n_samples}, repeated {n_repeat} times\n")
    
    print(f"Overall average carbon density (> {threshold}): {avg_mean:.2f} ± {avg_std:.2f} MgC/m²")
    print(f"Edge-effect average carbon density: {edge_mean:.2f} ± {edge_std:.2f} MgC/m²")
    print(f"Interior (non-edge) average carbon density: {interior_mean:.2f} ± {interior_std:.2f} MgC/m²")

    return {
        "overall_mean": avg_mean, "overall_std": avg_std,
        "edge_mean": edge_mean, "edge_std": edge_std,
        "interior_mean": interior_mean, "interior_std": interior_std
    }

forest_carbon("Huangshan National Park/Huangshan_National_Park.tif", threshold=50, edge_pixels=10)
