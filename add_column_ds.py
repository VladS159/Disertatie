from datasets import load_dataset

# 1. CONFIGURATION
# ---------------------------------------------------------
SOURCE_DATASET = "VladS159/common_voice_17_0_romanian_speech_synthesis"
# Choose a name for your new repo where the prepped data will live
NEW_REPO_NAME = "VladS159/common_voice_17_0_without_synthetic_data" 
# Ensure you are logged in via terminal (huggingface-cli login) or paste token below
HF_TOKEN = "YOUR_TOKEN_HERE" 

# 2. LOAD DATASET
# ---------------------------------------------------------
print(f"Loading {SOURCE_DATASET}...")
# This loads all available splits (train, test, etc.)
dataset = load_dataset(SOURCE_DATASET)

# 3. ADD COLUMN
# ---------------------------------------------------------
def add_synthetic_flag(example):
    # Initialize as False because the source data is human
    example["is_synthetic"] = False 
    return example

print("Adding 'is_synthetic' column...")
# map applies the function to every row in every split
dataset = dataset.map(add_synthetic_flag)

# 4. VERIFY & PUSH
# ---------------------------------------------------------
print("Example row after modification:")
print(dataset["train"][0]) # Just to check the column exists

print(f"Pushing to {NEW_REPO_NAME}...")
dataset.push_to_hub(NEW_REPO_NAME, token=HF_TOKEN)

print("Success! Dataset uploaded.")