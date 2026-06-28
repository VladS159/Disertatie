import os
import librosa
import soundfile as sf
from glob import glob

def process_audio_files(input_folder, output_folder, target_sr=22050):
    """
    Resamples .wav files to target_sr and renames them sequentially (1.wav, 2.wav, etc.)
    """
    
    # 1. Ensure the output directory exists
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Created output folder: {output_folder}")

    # 2. Get list of wav files and SORT them
    # Sorting is crucial to ensure 006_01_0001 becomes 1.wav and 006_01_0002 becomes 2.wav
    search_path = os.path.join(input_folder, "*.wav")
    files = sorted(glob(search_path))

    if not files:
        print("No .wav files found in the input folder.")
        return

    print(f"Found {len(files)} files. Starting processing...")
    print("-" * 40)

    # 3. Iterate, Resample, and Rename
    for index, file_path in enumerate(files, start=1):
        try:
            # Define new filename (e.g., 1.wav)
            new_filename = f"{index}.wav"
            output_path = os.path.join(output_folder, new_filename)

            # Load audio. librosa.load automatically resamples to 'sr'
            # y is the audio time series, s is the sampling rate
            y, s = librosa.load(file_path, sr=target_sr)

            # Write the file to the new location
            sf.write(output_path, y, target_sr)

            # Extract just the old filename for display
            old_filename = os.path.basename(file_path)
            print(f"[{index}/{len(files)}] Processed: {old_filename} -> {new_filename}")

        except Exception as e:
            print(f"Error processing {file_path}: {e}")

    print("-" * 40)
    print("Batch processing complete.")

# --- Configuration ---
if __name__ == "__main__":
    # Change these paths to your actual folder locations
    INPUT_DIR = "031_dataset/wavs_16000"
    OUTPUT_DIR = "031_dataset/wavs"
    
    process_audio_files(INPUT_DIR, OUTPUT_DIR, target_sr=22050)