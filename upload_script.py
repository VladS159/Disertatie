import pandas as pd
from datasets import load_dataset, Dataset, DatasetDict, Audio
import os

# --- Configuration ---
TXT_FILE_PATH = "transcriptions.txt" # Rename this to your file name
DATASET_NAME = "VladS159/Vlad_TTS" # Change to your desired name and namespace (e.g., 'me/my-speech-data')
AUDIO_FOLDER = "wavs"

def create_hf_dataset(txt_file, audio_dir):
    """
    Loads the data from the text file, constructs the file paths, and creates a Hugging Face Dataset.
    """
    print(f"Loading data from {txt_file}...")
    
    # 1. Read the text file into a pandas DataFrame
    # The file is pipe-separated (|) and has no header
    df = pd.read_csv(txt_file, sep="|", header=None, names=["file_path", "text"])

    # 2. Convert relative paths to absolute paths
    # The paths in the TXT file are relative to the folder containing the TXT file.
    # We must construct the full path to the audio file.
    
    # Assuming your structure is:
    # ├── your_metadata_file.txt
    # └── wavs/
    #     ├── 1.wav
    #     └── 2.wav
    
    # Construct the full path: [current_directory]/[wavs_folder]/[file_path_from_txt]
    # Note: df["file_path"] already contains 'wavs/1.wav', so we just need the base directory.
    base_dir = os.path.dirname(txt_file) if os.path.dirname(txt_file) else "."
    
    # In your case, the file paths in the TXT file already look correct 
    # and are relative to the TXT file's location.
    # Let's ensure the path is absolute for the 'datasets' library to find it easily.
    df["full_path"] = df["file_path"].apply(
        lambda x: os.path.abspath(os.path.join(base_dir, x))
    )
    
    # 3. Create the Hugging Face Dataset
    data_dict = {
        "audio": df["full_path"].tolist(),
        "text": df["text"].tolist(),
    }

    dataset = Dataset.from_dict(data_dict)
    
    # 4. Cast the 'audio' column to the Audio feature type
    # This instructs the Hugging Face 'datasets' library to load and resample the audio
    # when the dataset is later loaded by others. We use 'full_path' as the source.
    dataset = dataset.cast_column("audio", Audio())

    # 5. Create a DatasetDict (optional, but good practice for 'train', 'test', etc.)
    # We will put all data into a 'train' split for simplicity here.
    dataset_dict = DatasetDict({"train": dataset})
    
    print(f"Dataset created with {len(dataset)} examples.")
    return dataset_dict

if __name__ == "__main__":
    
    # Replace the placeholder file name
    if TXT_FILE_PATH == "your_metadata_file.txt":
         print("!!! IMPORTANT: Please update TXT_FILE_PATH in the script !!!")
         exit()
         
    # Load and process the data
    dataset_dict = create_hf_dataset(TXT_FILE_PATH, AUDIO_FOLDER)

    # --- Upload to Hugging Face Hub ---
    print(f"\nPushing dataset to the Hub as {DATASET_NAME}...")
    
    # The push_to_hub function handles packaging the dataset and uploading 
    # the audio files that are referenced in the 'audio' column.
    dataset_dict.push_to_hub(DATASET_NAME)
    
    print("\n✅ Upload complete!")
    print(f"Your dataset is available here: https://huggingface.co/datasets/{DATASET_NAME}")