# -*- coding: utf-8 -*-
import os
import gc
import torch
import evaluate
import warnings
from tqdm import tqdm
from datasets import load_dataset, Audio
from transformers import (
    WhisperForConditionalGeneration,
    WhisperTokenizer,
    WhisperFeatureExtractor,
    WhisperProcessor,
)
from peft import PeftModel, PeftConfig, set_peft_model_state_dict
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
import transformers

# Silence non-critical warnings to keep the progress bar clean
transformers.logging.set_verbosity_error()
warnings.filterwarnings("ignore", category=UserWarning)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 1. Define the evaluation queue
evaluation_queue = [
    {"id": "VladS159/whisper-medium-8000-steps_10_percent_4_speakers_synthetic_data_27_05_2026", "revision": "main"},
    {"id": "VladS159/whisper-medium-8000-steps_15_percent_4_speakers_synthetic_data_14_05_2026", "revision": "main"},
    {"id": "VladS159/whisper-medium-8000-steps_20_percent_4_speakers_synthetic_data_13_05_2026", "revision": "main"},
    {"id": "VladS159/whisper-medium-8000-steps_40_percent_8_speakers_synthetic_data_12_05_2026", "revision": "main"},
    {"id": "VladS159/whisper-medium-8000-steps_50_percent_8_speakers_synthetic_data_06_04_2026", "revision": "main"},
    {"id": "VladS159/whisper-medium-8000-steps_30_percent_8_speakers_synthetic_data_03_04_2026", "revision": "main"},
    {"id": "VladS159/whisper-medium-8000-steps_40_percent_6_speakers_synthetic_data_30_03_2026", "revision": "main"},
    {"id": "VladS159/whisper-medium-8000-steps_50_percent_6_speakers_synthetic_data_29_03_2026", "revision": "main"},
    {"id": "VladS159/whisper-medium-8000-steps_30_percent_6_speakers_synthetic_data_25_03_2026", "revision": "main"},
    {"id": "VladS159/whisper-medium-8000-steps_10_percent_6_speakers_synthetic_data_24_03_2026", "revision": "main"},
    {"id": "VladS159/whisper-medium-8000-steps_15_percent_6_speakers_synthetic_data_16_03_2026", "revision": "main"},
    {"id": "VladS159/whisper-medium-8000-steps_20_percent_6_speakers_synthetic_data_15_03_2026", "revision": "main"},
    {"id": "VladS159/whisper-medium-8000-steps_20_percent_6_speakers_synthetic_data_15_03_2026", "revision": "19b76d810309f58ed72a5e30b2f129a1ad18998e"}
]

output_file = "whisper_evaluation_results.txt"

with open(output_file, "w", encoding="utf-8") as f:
    f.write("Whisper Model Evaluation Results (CER & WER)\n")
    f.write("=" * 50 + "\n\n")
    f.flush()

# 2. Load Processor, Dataset, and Metrics ONCE
base_multilingual_id = "openai/whisper-medium"

print(f"Loading tokenizer and processor...")
tokenizer = WhisperTokenizer.from_pretrained(base_multilingual_id, use_fast=True)
feature_extractor = WhisperFeatureExtractor.from_pretrained(base_multilingual_id)
processor = WhisperProcessor(feature_extractor=feature_extractor, tokenizer=tokenizer)

def is_audio_short(sample, max_duration=30):
    audio = sample["audio"]
    audio_array = audio["array"]
    sampling_rate = audio["sampling_rate"]
    return (len(audio_array) / sampling_rate) <= max_duration

print("Loading FLEURS dataset...")
dataset = load_dataset("google/fleurs", "ro_ro", split="test", trust_remote_code=True)
dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
dataset = dataset.filter(is_audio_short)

# >>> LIMIT DATASET TO 500 SAMPLES <<<
dataset = dataset.select(range(min(500, len(dataset))))
print(f"Dataset successfully limited to {len(dataset)} samples for evaluation.")

wer_metric = evaluate.load("wer")
cer_metric = evaluate.load("cer")

# 3. Iterate over the queue
for run in evaluation_queue:
    model_id = run["id"]
    revision_hash = run["revision"]
    
    print(f"\n{'='*50}")
    print(f"Evaluating Model: {model_id}\nTarget Revision: {revision_hash}")
    print(f"{'='*50}")

    try:
        base_model = WhisperForConditionalGeneration.from_pretrained(base_multilingual_id).to(device)
        config = PeftConfig.from_pretrained(model_id)
        model = PeftModel(base_model, config)

        weights_path = hf_hub_download(
            repo_id=model_id,
            filename="adapter_model.safetensors",
            revision=revision_hash
        )

        adapters_weights = load_file(weights_path)
        load_result = model.load_state_dict(adapters_weights, strict=False)
        
        if len(load_result.unexpected_keys) > 0:
            set_peft_model_state_dict(model, adapters_weights)

        model.to(device)
        model.eval()

    except Exception as e:
        error_msg = f"Failed to load adapter for {model_id} (Rev: {revision_hash}). Error: {e}"
        print(error_msg)
        with open(output_file, "a", encoding="utf-8") as f:
            f.write(f"Model: {model_id}\nRevision: {revision_hash}\nERROR: {e}\n{'-'*50}\n")
            f.flush()
        
        if 'model' in locals(): del model
        if 'base_model' in locals(): del base_model
        gc.collect()
        torch.cuda.empty_cache()
        continue

    predictions = []
    references = []

    print(f"\nStarting transcription of {len(dataset)} samples...")
    
    # Extract just the end of the model name to keep the progress bar clean
    short_model_name = model_id.split("/")[-1][:30] + "..." 
    
    for sample in tqdm(dataset, desc=f"Evaluating {short_model_name}", unit="audio", dynamic_ncols=True):
        audio = sample["audio"]["array"]
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(device)

        with torch.no_grad():
            predicted_ids = model.generate(
                inputs,
                max_new_tokens=128,
                min_new_tokens=1,
                num_beams=5,
                do_sample=False
            )

        transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]

        if not transcription.strip():
            transcription = processor.tokenizer.decode(predicted_ids[0], skip_special_tokens=False)

        predictions.append(transcription.strip())
        references.append(sample['raw_transcription'])

    # 4. Calculate Metrics
    wer = round(100 * wer_metric.compute(references=references, predictions=predictions), 2)
    cer = round(100 * cer_metric.compute(references=references, predictions=predictions), 2)

    print(f"\nResults for {model_id} (Rev: {revision_hash}):")
    print(f"WER : {wer}")
    print(f"CER : {cer}")

    # 5. Save the results IMMEDIATELY to the text file
    print(f"Writing results to {output_file}...")
    with open(output_file, "a", encoding="utf-8") as f:
        f.write(f"Model: {model_id}\n")
        f.write(f"Revision: {revision_hash}\n")
        f.write(f"WER: {wer}\n")
        f.write(f"CER: {cer}\n")
        f.write("-" * 50 + "\n")
        f.flush()

    # 6. Clear memory
    del model
    del base_model
    gc.collect()
    torch.cuda.empty_cache()

print(f"\nAll evaluations complete! Results securely saved in '{output_file}'.")