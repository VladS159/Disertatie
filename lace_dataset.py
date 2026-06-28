import os
import random
import numpy as np
import librosa
from datasets import load_dataset, Audio
from piper import PiperVoice

# =========================================================
# CONFIG
# =========================================================

# REDACTED: Never hardcode your real token!
HF_TOKEN = "YOUR_TOKEN_HERE"

# 1. DEFINE YOUR LIST OF MODELS HERE
SPEAKER_MODELS = [
    "004_dataset/model_004_8500.onnx",
    "017_dataset/model_017_8500.onnx", 
    "019_dataset/model_019_8500.onnx",
    "020_dataset/model_020_8500.onnx",
]

ORIGINAL_DATASET = "VladS159/common_voice_17_0_romanian_speech_synthesis"
LACING_PERCENTAGE = 0.1
NEW_DATASET_NAME = f"VladS159/romanian_speech_dataset_with_{int(LACING_PERCENTAGE*100)}_percent_{len(SPEAKER_MODELS)}_speakers_synthetic_data"

TARGET_SAMPLING_RATE = 48000  # Common Voice SR

# =========================================================
# LOAD PIPER MODELS (ONCE)
# =========================================================

print("Loading Piper models...")
LOADED_VOICES = []

# 2. LOOP THROUGH THE LIST AND LOAD ALL VOICES
for model_path in SPEAKER_MODELS:
    print(f"Loading {model_path}...")
    LOADED_VOICES.append(PiperVoice.load(model_path))

# Piper native sampling rate (we assume all your Piper models use the same SR)
PIPER_SR = LOADED_VOICES[0].config.sample_rate
print(f"Piper sample rate: {PIPER_SR}")

# =========================================================
# LOAD DATASET
# =========================================================

print("Loading dataset...")
ds = load_dataset(ORIGINAL_DATASET)
dataset_dict = ds.cast_column(
    "audio", Audio(sampling_rate=TARGET_SAMPLING_RATE)
)

total_rows = len(dataset_dict["train"])
num_to_lace = int(total_rows * LACING_PERCENTAGE)
indices_to_lace = set(random.sample(range(total_rows), num_to_lace))

print(f"Lacing {num_to_lace}/{total_rows} samples ({LACING_PERCENTAGE*100}%).")

# =========================================================
# TTS INFERENCE (PURE PYTHON)
# =========================================================

# 3. PASS THE PRE-LOADED VOICE OBJECT DIRECTLY
def my_tts_inference(text: str, voice: PiperVoice) -> np.ndarray:
    """
    Returns float32 waveform at TARGET_SAMPLING_RATE
    """
    try:
        audio_chunks = []

        for chunk in voice.synthesize(text):
            # chunk.audio_int16_bytes → bytes
            int16_audio = np.frombuffer(
                chunk.audio_int16_bytes, dtype=np.int16
            )
            audio_chunks.append(int16_audio)

        if not audio_chunks:
            raise ValueError("Empty TTS output")

        audio_int16 = np.concatenate(audio_chunks)

        # Convert to float32 [-1, 1]
        audio_float = audio_int16.astype(np.float32) / 32768.0

        # Resample if needed
        if PIPER_SR != TARGET_SAMPLING_RATE:
            audio_float = librosa.resample(
                audio_float,
                orig_sr=PIPER_SR,
                target_sr=TARGET_SAMPLING_RATE
            )

        return audio_float.astype(np.float32)

    except Exception as e:
        print(f"TTS failed for text '{text[:30]}...': {e}")
        return np.zeros(TARGET_SAMPLING_RATE, dtype=np.float32)

# =========================================================
# DATASET MAP FUNCTION
# =========================================================

def lace_train_split(batch, idx):
    try:
        if idx in indices_to_lace:
            text = batch["sentence"]
            
            # 4. RANDOMLY PICK ONE OF THE LOADED VOICES
            chosen_voice = random.choice(LOADED_VOICES) 
            
            wav_data = my_tts_inference(text, chosen_voice)
            batch["is_synthetic"] = True
        else:
            wav_data = batch["audio"]["array"]
            batch["is_synthetic"] = False

        wav_data = np.squeeze(np.asarray(wav_data, dtype=np.float32))

        if wav_data.size == 0:
            wav_data = np.zeros(TARGET_SAMPLING_RATE, dtype=np.float32)

        batch["audio"]["array"] = wav_data
        batch["audio"]["sampling_rate"] = TARGET_SAMPLING_RATE

    except Exception as e:
        print(f"Error at row {idx}: {e}")
        batch["audio"]["array"] = np.zeros(TARGET_SAMPLING_RATE, dtype=np.float32)
        batch["audio"]["sampling_rate"] = TARGET_SAMPLING_RATE
        batch["is_synthetic"] = False

    return batch

# =========================================================
# PROCESS DATASET
# =========================================================

print("Processing TRAIN split (Lacing synthetic data)...")
dataset_dict["train"] = dataset_dict["train"].map(
    lace_train_split,
    with_indices=True,
    load_from_cache_file=False
)

# =========================================================
# FIX: UNIFORMIZE OTHER SPLITS
# =========================================================
# We must add the 'is_synthetic' column to 'test', 'validation', etc.
# otherwise push_to_hub will fail with a Feature Mismatch error.

def add_synthetic_false(batch):
    batch["is_synthetic"] = False
    return batch

for split in dataset_dict.keys():
    if split != "train":
        print(f"Syncing columns for '{split}' split...")
        dataset_dict[split] = dataset_dict[split].map(add_synthetic_false)

# =========================================================
# PUSH TO HUB
# =========================================================

print(f"Pushing dataset to HF Hub: {NEW_DATASET_NAME}")
dataset_dict.push_to_hub(NEW_DATASET_NAME, token=HF_TOKEN)

print("✅ Done!")
