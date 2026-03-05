import json
import os
import random
from transformers import AutoTokenizer

# Define directories with normalized paths for Windows
DATASET_DIR = os.path.normpath(r'C:\Users\Chivukula\100daysofcode\Text_2_CAD_private\prompt2cad\deepcad_derived\data\data_annotation')
DATASET_FILE = os.path.join(DATASET_DIR, 'dataset.jsonl')
OUTPUT_FILE = os.path.join(DATASET_DIR, 'subsampled_dataset.jsonl')
TOKEN_LIMIT = 2048
SAMPLE_SIZE = 10000

def count_keywords(entry):
    """Return the number of keywords in the entry."""
    return len(entry.get('keywords', []))

def subsample_dataset():
    """
    Subsample pairs from dataset.jsonl with combined tokens <= 2048,
    prioritizing pairs with more keywords.
    """
    # Initialize tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            "mistralai/Mistral-7B-Instruct-v0.3",
            token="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"  # Replace with your Hugging Face token
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    except Exception as e:
        print(f"Error loading tokenizer: {e}")
        return

    # Load dataset.jsonl
    pairs = []
    total_entries = 0
    try:
        with open(DATASET_FILE, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    entry = json.loads(line.strip())
                    total_entries += 1
                    prompt = entry.get('prompt', '')
                    output = entry.get('output', '')
                    # Count tokens
                    prompt_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
                    output_tokens = len(tokenizer.encode(output, add_special_tokens=False))
                    combined_tokens = prompt_tokens + output_tokens
                    if combined_tokens <= TOKEN_LIMIT:
                        entry['combined_tokens'] = combined_tokens
                        entry['keyword_count'] = count_keywords(entry)
                        pairs.append(entry)
                except Exception as e:
                    print(f"Error processing entry {total_entries}: {e}")
                    continue
        print(f"Total entries processed: {total_entries}")
        print(f"Entries with <= {TOKEN_LIMIT} tokens: {len(pairs)}")
    except FileNotFoundError:
        print(f"Dataset file not found: {DATASET_FILE}")
        return
    except Exception as e:
        print(f"Error reading {DATASET_FILE}: {e}")
        return

    # Check if enough pairs are available
    if len(pairs) < SAMPLE_SIZE:
        print(f"Error: Only {len(pairs)} pairs available, need {SAMPLE_SIZE}")
        return

    # Sort by keyword count (descending) and sample
    pairs.sort(key=lambda x: x['keyword_count'], reverse=True)
    subsampled_pairs = random.sample(pairs, SAMPLE_SIZE)
    print(f"Subsampled {SAMPLE_SIZE} pairs with highest keyword counts")

    # Save to output file
    try:
        os.makedirs(DATASET_DIR, exist_ok=True)
        with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
            for entry in subsampled_pairs:
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')
        print(f"Subsampled dataset saved to: {OUTPUT_FILE}")
    except Exception as e:
        print(f"Error writing to {OUTPUT_FILE}: {e}")

if __name__ == "__main__":
    subsample_dataset()