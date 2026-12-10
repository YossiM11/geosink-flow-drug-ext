# -----------------------------------------------------------------------------
# Copied from reference/geosink-drug-ot/src/utils/get_ckpt.py (lab code, a694614).
# Changes (drug-ext): none (verbatim copy).
# -----------------------------------------------------------------------------
import os
import yaml
import re

def find_largest_epoch_ckpt(folder_path):
    max_epoch = -1
    largest_file = None
    checkpoints_path = os.path.join(folder_path, "checkpoints")
    
    # Ensure the checkpoints directory exists
    if os.path.isdir(checkpoints_path):
        for file_name in os.listdir(checkpoints_path):
            match = re.search('best.ckpt', file_name)
            if match: 
                largest_file = file_name
            else:
                # Match filenames with the format epoch_xxx.ckpt
                match = re.search(r'epoch_(\d+)\.ckpt', file_name)
                if match:
                    epoch_num = int(match.group(1))
                    if epoch_num > max_epoch:
                        max_epoch = epoch_num
                        largest_file = file_name
    return largest_file

def get_nested_config_value(config, key_path):
    """
    Recursively searches for the value of a key path in a nested dictionary.
    
    Parameters:
    - config (dict): The dictionary to search.
    - key_path (str): The key path to look for (e.g., "data.top_cad_only").
    
    Returns:
    - Value if found, otherwise None.
    """
    keys = key_path.split(".")
    for key in keys:
        if isinstance(config, dict) and key in config:
            config = config[key]
        else:
            return None
    return config

def get_paired_checkpoint(sweep_path_or_file, pair_parameters = {}):
    """
    Find the matching checkpoint based on pair_parameters, either by:
    1. Searching for the folder in a sweep directory with the highest epoch checkpoint, or
    2. Directly using a specified checkpoint file.

    Parameters:
    - sweep_path_or_file (str): Path to the sweep directory or a specific checkpoint file.
    - pair_parameters (dict): Dictionary of parameters to match against the config.yaml in each folder (if using a sweep folder).

    Returns:
    - str: Path to the appropriate checkpoint file.
    """

    # Check if the input is a directory (sweep folder) or a file (specific checkpoint)
    if os.path.isdir(sweep_path_or_file):
        # Loop through each subfolder in the sweep directory
        for folder in sorted(os.listdir(sweep_path_or_file)):
            if folder == ".submit":  # Skip the .submit folder
                continue
            folder_path = os.path.join(sweep_path_or_file, folder)
            config_path = os.path.join(folder_path, ".hydra", "config.yaml")
            
            # Check if config.yaml exists
            if os.path.isfile(config_path):
                with open(config_path, "r") as config_file:
                    config = yaml.safe_load(config_file)
                    
                    # Check if all pair parameters match in the loaded config
                    matches = all(get_nested_config_value(config, key) == value for key, value in pair_parameters.items())
                    
                    if matches:
                        # If there's a match, find the largest epoch checkpoint in this folder
                        largest_ckpt = find_largest_epoch_ckpt(folder_path)
                        if largest_ckpt:
                            return os.path.join(folder_path, "checkpoints", largest_ckpt)
        # Return None if no matching configuration is found
        return ValueError("Invalid path provided. no matching configuration is found. ")

    elif os.path.isfile(sweep_path_or_file):
        # If a specific checkpoint file is provided, just return it
        return sweep_path_or_file

    # If neither a valid directory nor file, raise an error
    raise ValueError("Invalid path provided. Please provide a sweep folder path or a specific checkpoint file path.")

if __name__ == "__main__":
    # Define the path to your sweep results
    sweep_path_or_file = '/home/mila/s/shuang.ni/scratch/geosink-te/logs/sweep_train_ae_lightning/multiruns/pca_pertub_seq/'
    # sweep_path_or_file = '/home/mila/s/shuang.ni/scratch/geosink-te/logs/sweep_train_ae_lightning/multiruns/pca_pertub_seq/0/checkpoints/epoch_093.ckpt'

    # Define the parameters you want to match in config.yaml
    pair_parameters = {
        "data.top_edist_only": False,
        "data.top_cad_only": True
    }

    # Get the path to the highest epoch checkpoint in the matched folder
    checkpoint_path = get_paired_checkpoint(sweep_path_or_file, pair_parameters)

    if checkpoint_path:
        print(f"Found checkpoint: {checkpoint_path}")
    else:
        print("No matching configuration found.")