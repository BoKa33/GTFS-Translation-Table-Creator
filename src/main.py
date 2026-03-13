import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
from rapidfuzz import fuzz
import re
import time
import os
import sys
from dotenv import load_dotenv

# --- Configuration ---
load_dotenv()

# The base directory where both datasets live (e.g., "Experiments/temp_gtfs")
BASE_DATA_DIR = os.getenv("BASE_DATA_DIR", "Experiments/temp_gtfs")

# Construct paths relative to the base directory
DELFI_STOPS = os.path.join(BASE_DATA_DIR, "delfi", "stops.txt")
GTFS_DE_STOPS = os.path.join(BASE_DATA_DIR, "gtfs_de", "stops.txt")
OUTPUT_FILE = os.path.join(BASE_DATA_DIR, "translation_table_stops.csv")

# --- Normalization Dictionary ---
TRANSIT_MAP = {
    r'\bstr\b\.?': 'straße',
    r'\bbhf\b\.?': 'bahnhof',
    r'\bpl\b\.?': 'platz',
    r'\ba\.-bebel\b': 'august-bebel',
    r'\bk\.-marx\b': 'karl-marx',
    r'\bg\.-hauptmann\b': 'gerhart-hauptmann',
    r'\bs\+u\b': '',
    r'\bu-bhf\b': '',
    r'\bs-bhf\b': '',
    r'\b(h)\b': '',
    r'\bf\b\.?\s+': 'frankfurt ',
    r'\bm\b\.?\s+': 'münchen ',
    r'\bb\b\.?\s+': 'berlin ',
    r'\bh\b\.?\s+': 'hamburg ',
}

def clean_name(name):
    if not isinstance(name, str): return ""
    name = name.lower()
    for pattern, replacement in TRANSIT_MAP.items():
        name = re.sub(pattern, replacement, name)
    name = re.sub(r'\(.*?\)', '', name) # Remove (Berlin) etc.
    name = re.sub(r'[^a-z0-9]', '', name) # Only alphanumeric
    return name.strip()

def run_stop_matching():
    if not os.path.exists(DELFI_STOPS) or not os.path.exists(GTFS_DE_STOPS):
        print(f"Error: Could not find GTFS files in the base directory.")
        print(f"Base Directory: {BASE_DATA_DIR}")
        print(f"Looking for:")
        print(f" - {DELFI_STOPS}")
        print(f" - {GTFS_DE_STOPS}")
        return

    print(f"--- GTFS Stop Matcher ---")
    print(f"Base Directory: {BASE_DATA_DIR}")
    
    print(f"Loading datasets...")
    df_d = pd.read_csv(DELFI_STOPS, dtype={'stop_id': str})
    df_g = pd.read_csv(GTFS_DE_STOPS, dtype={'stop_id': str})
    
    # 1. Prepare DELFI (The Primary Skeleton)
    print("Preparing DELFI spatial index...")
    df_d['clean_name'] = df_d['stop_name'].apply(clean_name)
    coords_d = df_d[['stop_lat', 'stop_lon']].values
    tree_d = cKDTree(coords_d)

    # 2. Prepare GTFS.DE
    df_g['clean_name'] = df_g['stop_name'].apply(clean_name)

    matches = []
    unmatched_indices = []
    
    print(f"Phase 1: Standard Matching (50m)...")
    start_time = time.time()

    for idx, g_row in df_g.iterrows():
        g_lat, g_lon = g_row['stop_lat'], g_row['stop_lon']
        g_clean = g_row['clean_name']
        
        # Spatial search (within ~50 meters)
        indices = tree_d.query_ball_point([g_lat, g_lon], 0.0005)
        
        best_match = None
        best_score = 0
        
        if indices:
            for d_idx in indices:
                d_row = df_d.iloc[d_idx]
                score = fuzz.ratio(g_clean, d_row['clean_name'])
                if score > 85 or g_clean in d_row['clean_name'] or d_row['clean_name'] in g_clean:
                    if score > best_score:
                        best_score = score
                        best_match = d_row
        
        if best_match is not None:
            matches.append({
                'gtfs_de_id': g_row['stop_id'],
                'gtfs_de_name': g_row['stop_name'],
                'delfi_id': best_match['stop_id'],
                'delfi_name': best_match['stop_name'],
                'match_score': best_score,
                'method': 'spatial_50m'
            })
        else:
            unmatched_indices.append(idx)

    print(f"Phase 2: Rescue Mission ({len(unmatched_indices)} stops, 150m)...")
    for idx in unmatched_indices:
        g_row = df_g.iloc[idx]
        g_lat, g_lon = g_row['stop_lat'], g_row['stop_lon']
        g_clean = g_row['clean_name']
        
        # Wider search (within ~150 meters)
        indices = tree_d.query_ball_point([g_lat, g_lon], 0.0015)
        
        best_match = None
        best_score = 0
        
        if indices:
            for d_idx in indices:
                d_row = df_d.iloc[d_idx]
                score = fuzz.token_set_ratio(g_clean, d_row['clean_name'])
                
                # Heuristic: if very close, accept lower name similarity
                dist_sq = (g_lat-d_row['stop_lat'])**2 + (g_lon-d_row['stop_lon'])**2
                if (score > 80) or (dist_sq < 0.00000004 and score > 60): # <~20m
                    if score > best_score:
                        best_score = score
                        best_match = d_row
            
            if best_match is not None:
                matches.append({
                    'gtfs_de_id': g_row['stop_id'],
                    'gtfs_de_name': g_row['stop_name'],
                    'delfi_id': best_match['stop_id'],
                    'delfi_name': best_match['stop_name'],
                    'match_score': best_score,
                    'method': 'rescue_150m'
                })

    # 3. Save Results
    df_result = pd.DataFrame(matches)
    df_result.to_csv(OUTPUT_FILE, index=False)
    
    # Report
    total_g = len(df_g)
    matched_count = len(df_result)
    print(f"\n--- Stop Matching Report ---")
    print(f"Total GTFS.DE Stops: {total_g}")
    print(f"Matched Stops: {matched_count} ({matched_count/total_g*100:.2f}%)")
    print(f"Unmatched: {total_g - matched_count}")
    print(f"Execution Time: {time.time() - start_time:.2f}s")
    print(f"Translation table saved to: {OUTPUT_FILE}")

if __name__ == "__main__":
    run_stop_matching()
