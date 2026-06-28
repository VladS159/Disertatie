import os
import torch
import evaluate
import numpy as np
import gc
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Union
from tqdm import tqdm

from huggingface_hub import login
from datasets import load_dataset, DatasetDict, Audio
from transformers import (
    WhisperFeatureExtractor,
    WhisperTokenizer,
    WhisperProcessor,
    WhisperForConditionalGeneration,
    BitsAndBytesConfig,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    TrainerCallback,
    TrainingArguments,
    TrainerState,
    TrainerControl
)
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
from peft import (
    prepare_model_for_kbit_training,
    LoraConfig,
    get_peft_model,
    PeftModel,
    PeftConfig
)
from torch.utils.data import DataLoader

login(token="YOUR_TOKEN_HERE")

# --- 1. SETUP ---
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

PERCENTAGE = "10"
NO_SPEAKERS = "4"
DATE = "27_05_2026"

# UPDATED: Use Medium
model_name_or_path = "openai/whisper-medium"
task = "transcribe"
dataset_name = f"VladS159/romanian_speech_dataset_with_{PERCENTAGE}_percent_{NO_SPEAKERS}_speakers_synthetic_data"
language = "Romanian"
language_abbr = "ro"
output_dir = f"whisper-medium-8000-steps_{PERCENTAGE}_percent_{NO_SPEAKERS}_speakers_synthetic_data_{DATE}"
hub_id = "VladS159/" + output_dir
dataset_tags = f"Common Voice 17.0 {PERCENTAGE}% Synthetic {NO_SPEAKERS} Speakers"

# --- 2. DATASET LOADING ---
common_voice = DatasetDict()

common_voice["train"] = load_dataset(dataset_name, split="train", token=True)
common_voice["test"] = load_dataset(dataset_name, split="test", token=True)
common_voice = common_voice.remove_columns(["is_synthetic"])

# --- 3. PROCESSORS ---
feature_extractor = WhisperFeatureExtractor.from_pretrained(model_name_or_path)
tokenizer = WhisperTokenizer.from_pretrained(model_name_or_path, language=language, task=task)
processor = WhisperProcessor.from_pretrained(model_name_or_path, language=language, task=task)

tokenizer.pad_token = tokenizer.eos_token 

common_voice = common_voice.cast_column("audio", Audio(sampling_rate=16000))
common_voice = common_voice.filter(lambda x: x["sentence"] is not None and len(x["sentence"]) > 0)

def prepare_dataset(batch):
    audio = batch["audio"]
    batch["input_features"] = feature_extractor(audio["array"], sampling_rate=audio["sampling_rate"]).input_features[0]
    batch["labels"] = tokenizer(batch["sentence"]).input_ids
    return batch

import multiprocessing
num_cores = multiprocessing.cpu_count() - 6 

common_voice = common_voice.map(
    prepare_dataset, 
    remove_columns=common_voice.column_names["train"], 
    num_proc=num_cores
)

# --- 4. DATA COLLATOR ---
@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch

data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)
metric = evaluate.load("wer")

# --- 5. MODEL LOADING (UPDATED FOR MEDIUM) ---
# CHANGE: For Medium, we enable 8-bit loading to save VRAM
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True, 
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

model = WhisperForConditionalGeneration.from_pretrained(
    model_name_or_path,
    quantization_config=bnb_config, 
    device_map="auto"
)

# Prepare for kbit training (required when load_in_8bit=True)
model = prepare_model_for_kbit_training(model)

# Function to make inputs trainable (Critical for LoRA + Gradient Checkpointing)
def make_inputs_require_grad(module, input, output):
    output.requires_grad_(True)

model.model.encoder.conv1.register_forward_hook(make_inputs_require_grad)

def compute_metrics(pred):
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    label_ids[label_ids == -100] = tokenizer.pad_token_id

    pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

    def normalize(text):
        return re.sub(r"[^a-zA-Z0-9\s]", "", text.lower())

    pred_str_norm = [normalize(s) for s in pred_str]
    label_str_norm = [normalize(s) for s in label_str]

    wer = 100 * metric.compute(predictions=pred_str_norm, references=label_str_norm)
    return {"wer": wer}

# --- 6. PEFT CONFIG ---
# R=32 is still good, but you can increase to 64 for Medium if you want deeper adaptation
config = LoraConfig(r=32, lora_alpha=64, target_modules=["q_proj", "v_proj"], lora_dropout=0.05, bias="none")
model = get_peft_model(model, config)
model.print_trainable_parameters()

# --- 7. TRAINING ARGUMENTS ---
training_args = Seq2SeqTrainingArguments(
    output_dir=output_dir,
    # CHANGE: Reduce batch size for Medium (it uses more VRAM)
    per_device_train_batch_size=8, 
    gradient_accumulation_steps=2, # Increase this to simulate batch size of 16 (8*2)
    
    dataloader_num_workers=4, # Feeds data to the GPU asynchronously
    dataloader_pin_memory=True, # Speeds up CPU to GPU data transfer

    optim="adamw_8bit",

    # CHANGE: Medium learns well at 1e-4 or 2e-4. 1e-5 is usually too slow.
    learning_rate=1e-4, 
    
    warmup_steps=800,
    num_train_epochs=1,
    eval_strategy="steps",
    eval_steps=1600,     
    fp16=True,
    
    # CHANGE: Reduce eval batch size
    per_device_eval_batch_size=8, 
    
    generation_max_length=128, # Medium can handle slightly longer context safely
    logging_steps=100,
    max_steps=8000,
    remove_unused_columns=False,
    label_names=["labels"],
    
    predict_with_generate=True,
    metric_for_best_model="wer",
    greater_is_better=False,
    push_to_hub=True,
    hub_model_id=hub_id,

    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={'use_reentrant': False} 
)

# Callback to save only adapter weights
class SavePeftModelCallback(TrainerCallback):
    def on_save(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        checkpoint_folder = os.path.join(args.output_dir, f"{PREFIX_CHECKPOINT_DIR}-{state.global_step}")
        peft_model_path = os.path.join(checkpoint_folder, "adapter_model")
        kwargs["model"].save_pretrained(peft_model_path)
        return control

trainer = Seq2SeqTrainer(
    args=training_args,
    model=model,
    train_dataset=common_voice["train"],
    eval_dataset=common_voice["test"],
    data_collator=data_collator,
    tokenizer=processor.feature_extractor,
    compute_metrics=compute_metrics,
    callbacks=[SavePeftModelCallback],
)

# --- 8. PRE-TRAINING CONFIG ---
model.config.use_cache = False  

# Force cache ON for generation
model.generation_config.use_cache = True 
model.generation_config.language = "ro"
model.generation_config.task = "transcribe"
model.generation_config.forced_decoder_ids = None 

model.gradient_checkpointing_enable() 
model.enable_input_require_grads() 

# --- 9. TRAIN ---
trainer.train()

# --- 10. SAVE & PUSH ---
kwargs = {
    "dataset_tags": dataset_name,
    "dataset": dataset_tags,
    "language": "ro",
    "model_name": "Whisper Medium Ro - PEFT",
    "finetuned_from": "openai/whisper-medium",
    "tasks": "automatic-speech-recognition",
}

trainer.push_to_hub(**kwargs)

print("Training Complete!")