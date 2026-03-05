import json
import os
import csv
from transformers import AutoTokenizer

# Define directories with normalized paths for Windows
DATASET_DIR = os.path.normpath(r'C:\\Users\\Chivukula\\100daysofcode\\Text_2_CAD_private\\prompt2cad\\deepcad_derived\\data\\data_annotation')
DATASET_FILE = os.path.normpath(os.path.join(DATASET_DIR, 'dataset.jsonl'))
OUTPUT_CSV = os.path.normpath(os.path.join(DATASET_DIR, 'token_lengths.csv'))

def analyze_tokens():
    """
    Analyzes token lengths for prompts and outputs in dataset.jsonl using Mistral tokenizer.
    Saves results to a CSV file with columns: uid, prompt_level, prompt_tokens, output_tokens.
    """
    # Initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.3", token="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")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Ensure output directory exists
    try:
        os.makedirs(DATASET_DIR, exist_ok=True)
        print(f"Created/verified output directory: {DATASET_DIR}")
    except Exception as e:
        print(f"Error creating directory {DATASET_DIR}: {e}")
        return

    # Read dataset.jsonl and count tokens
    token_data = []
    total_entries = 0
    try:
        with open(DATASET_FILE, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    entry = json.loads(line.strip())
                    total_entries += 1
                    prompt = entry.get('prompt', '')
                    output = entry.get('output', '')
                    uid = entry.get('uid', '')
                    prompt_level = entry.get('prompt_level', '')

                    # Tokenize and count tokens
                    prompt_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
                    output_tokens = len(tokenizer.encode(output, add_special_tokens=False))

                    token_data.append({
                        'uid': uid,
                        'prompt_level': prompt_level,
                        'prompt_tokens': prompt_tokens,
                        'output_tokens': output_tokens
                    })
                except Exception as e:
                    print(f"Error processing entry {total_entries}: {e}")
                    continue
    except FileNotFoundError:
        print(f"Dataset file not found: {DATASET_FILE}")
        return
    except Exception as e:
        print(f"Error reading {DATASET_FILE}: {e}")
        return

    # Write results to CSV
    try:
        with open(OUTPUT_CSV, 'w', encoding='utf-8', newline='') as csv_f:
            writer = csv.DictWriter(csv_f, fieldnames=['uid', 'prompt_level', 'prompt_tokens', 'output_tokens'])
            writer.writeheader()
            for data in token_data:
                writer.writerow(data)
        print(f"Token lengths saved to: {OUTPUT_CSV}")
        print(f"Total entries processed: {total_entries}")
        print(f"Entries written to CSV: {len(token_data)}")
    except Exception as e:
        print(f"Error writing to {OUTPUT_CSV}: {e}")
        return

if __name__ == "__main__":
    analyze_tokens()