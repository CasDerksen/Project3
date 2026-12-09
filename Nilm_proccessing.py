"""Maakt per gebouw en apparaat een CSV-bestand van de bronbestanden.

Uitvoeren vanuit deze projectmap:
    python base_code/load_per_submap.py
"""

import pandas as pd
import zipfile
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_DIR / "datasets iecon" / "datasets iecon"
OUTPUT_DIR = PROJECT_DIR / "raw_data_per_submap"

def process_datasets():
    base_dir = INPUT_DIR
    out_dir = OUTPUT_DIR
    
    # House identifiers mapped to friendly names
    house_map = {
        'e4393': 'carport',
        '5335': 'buurthuis',
        '16ed': 'hoekhuis'
    }
    
    # Ensure the output directory exists
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Iterate over the folders inside the datasets directory
    if not base_dir.exists():
        print(f"Directory {base_dir} does not exist.")
        return
        
    for house_folder in base_dir.iterdir():
        if not house_folder.is_dir() or house_folder.name.startswith('.'):
            continue
            
        # Determine the house name
        house_name = None
        for key, name in house_map.items():
            if key in house_folder.name:
                house_name = name
                break
                
        if not house_name:
            print(f"Skipping unknown house folder: {house_folder.name}")
            continue
            
        print(f"Processing house: {house_name}")
        
        # Create a subfolder for this house in raw data
        house_out_dir = out_dir / house_name
        house_out_dir.mkdir(exist_ok=True)
        
        # Iterate over item folders (e.g., boiler-16eda211b788, etc.)
        for item_folder in house_folder.iterdir():
            if not item_folder.is_dir() or item_folder.name.startswith('.'):
                continue
                
            # Item name is usually everything before the first dash, or simply the folder name
            item_name = item_folder.name.split('-')[0].split('_')[0]
            
            # Find all zip files, sort them chronologically (they start with the date like YYMMDD)
            zip_files = sorted(list(item_folder.glob('*.zip')))
            
            if not zip_files:
                continue
                
            print(f"  -> Loading item: {item_name} ({len(zip_files)} files)")
            
            all_dfs = []
            
            # Read and append each csv
            for zip_path in zip_files:
                try:
                    with zipfile.ZipFile(zip_path, 'r') as z:
                        # Find the csv file inside the zip
                        csv_files = [f for f in z.namelist() if f.endswith('.csv')]
                        if csv_files:
                            with z.open(csv_files[0]) as f:
                                # Reading CSV - you may need to adjust kwargs if there are specific separators or date formats
                                df = pd.read_csv(f)
                                all_dfs.append(df)
                except Exception as e:
                    print(f"     Error reading {zip_path.name}: {e}")
                    
            if all_dfs:
                # Concatenate all dataframes for this item
                combined_df = pd.concat(all_dfs, ignore_index=True)
                
                # Save to raw data folder
                out_csv = house_out_dir / f"{house_name}_{item_name}.csv"
                combined_df.to_csv(out_csv, index=False)
                print(f"     Saved {out_csv}")

if __name__ == '__main__':
    process_datasets()
