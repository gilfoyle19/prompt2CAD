import glob
import os
import json
import random
import argparse
import re

# Define directories with normalized paths for Windows
PROMPT_DIR = os.path.normpath(r'C:\Users\Chivukula\100daysofcode\Text_2_CAD_private\prompt2cad\deepcad_derived\data\prompts')
SCRIPT_DIR = os.path.normpath(r'C:\Users\Chivukula\100daysofcode\Text_2_CAD_private\prompt2cad\deepcad_derived\data\cadquery')
OUTPUT_DIR = os.path.normpath(r'C:\Users\Chivukula\100daysofcode\Text_2_CAD_private\prompt2cad\deepcad_derived\data\data_annotation')
DATASET_FILE = os.path.normpath(os.path.join(OUTPUT_DIR, 'dataset.jsonl'))
LOG_FILE = os.path.normpath(os.path.join(OUTPUT_DIR, 'dataset_issues.txt'))

# Configuration
MAX_PAIRS = None  # Subsample to 100 pairs; set to None for all ~170K pairs

def extract_abstract_prompt(txt_content):
    """
    Extracts the Abstract Prompt section from a .txt file.
    """
    match = re.search(r'Abstract Prompt:\n(.*?)(?:\n\nBeginner Prompt:|\Z)', txt_content, re.DOTALL)
    return match.group(1).strip() if match else None

def extract_beginner_prompt(txt_content):
    """
    Extracts the Beginner Prompt section from a .txt file.
    """
    match = re.search(r'Beginner Prompt:\n(.*?)(?:\n\nIntermediate Prompt:|\Z)', txt_content, re.DOTALL)
    return match.group(1).strip() if match else None

def extract_intermediate_prompt(txt_content):
    """
    Extracts the Intermediate Prompt section from a .txt file.
    """
    match = re.search(r'Intermediate Prompt:\n(.*?)(?:\n\nExpert Prompt:|\Z)', txt_content, re.DOTALL)
    return match.group(1).strip() if match else None

def extract_expert_prompt(txt_content):
    """
    Extracts the Expert Prompt section from a .txt file.
    """
    match = re.search(r'Expert Prompt:\n(.*?)(?:\n\nKeywords:|\Z)', txt_content, re.DOTALL)
    return match.group(1).strip() if match else None

def extract_keywords(txt_content):
    """
    Extracts the Keywords section from a .txt file as a list of strings.
    """
    match = re.search(r'Keywords:\n(.*?)(?:\n\n|\Z)', txt_content, re.DOTALL)
    return [k.strip() for k in match.group(1).split(',') if k.strip()] if match else []

def get_prompts(txt_content, levels):
    """
    Extracts selected prompt levels without appending keywords.
    Returns a list of (prompt, level_name) tuples.
    """
    prompts = []
    if 'abstract' in levels or 'combined' in levels:
        if abstract_prompt := extract_abstract_prompt(txt_content):
            prompts.append((abstract_prompt, "abstract"))
    if 'beginner' in levels or 'combined' in levels:
        if beginner_prompt := extract_beginner_prompt(txt_content):
            prompts.append((beginner_prompt, "beginner"))
    if 'intermediate' in levels or 'combined' in levels:
        if intermediate_prompt := extract_intermediate_prompt(txt_content):
            prompts.append((intermediate_prompt, "intermediate"))
    if 'expert' in levels or 'combined' in levels:
        if expert_prompt := extract_expert_prompt(txt_content):
            prompts.append((expert_prompt, "expert"))
    return prompts

def create_dataset(levels):
    """
    Creates a JSON Lines dataset with selected prompt levels, keywords in separate field.
    """
    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        print(f"Created/verified output directory: {OUTPUT_DIR}")
    except Exception as e:
        print(f"Error creating directory {OUTPUT_DIR}: {e}")
        return

    missing_files = []
    invalid_prompts = []
    successful_pairs = 0
    txt_files = glob.glob(os.path.join(PROMPT_DIR, "**", "*.txt"), recursive=True)
    
    if not txt_files:
        print(f"No .txt files found in {PROMPT_DIR}")
        return
    
    if MAX_PAIRS is not None and len(txt_files) > MAX_PAIRS:
        txt_files = random.sample(txt_files, MAX_PAIRS)
        print(f"Subsampled to {MAX_PAIRS} pairs")
    
    try:
        with open(DATASET_FILE, 'w', encoding='utf-8') as dataset_f:
            for txt_path in txt_files:
                relative_path = os.path.normpath(os.path.relpath(txt_path, PROMPT_DIR))
                uid = os.path.splitext(relative_path)[0].replace('\\', '/')
                try:
                    with open(txt_path, 'r', encoding='utf-8') as f:
                        txt_content = f.read()
                except Exception as e:
                    print(f"Error reading {txt_path}: {e}")
                    missing_files.append(f"txt: {relative_path}")
                    continue
                
                prompts = get_prompts(txt_content, levels)
                keywords = extract_keywords(txt_content)
                if not prompts:
                    print(f"No valid prompts for selected levels in {txt_path}")
                    invalid_prompts.append(f"txt: {relative_path}")
                    continue
                if not keywords:
                    print(f"No Keywords found in {txt_path}")
                    keywords = []
                
                py_path = os.path.normpath(os.path.join(SCRIPT_DIR, os.path.splitext(relative_path)[0] + '.py'))
                if not os.path.exists(py_path):
                    print(f"No corresponding .py file found for {txt_path}: {py_path}")
                    missing_files.append(f"py: {relative_path}")
                    continue
                try:
                    with open(py_path, 'r', encoding='utf-8') as f:
                        py_content = f.read()
                except Exception as e:
                    print(f"Error reading {py_path}: {e}")
                    missing_files.append(f"py: {relative_path}")
                    continue
                
                for i, (prompt, prompt_level) in enumerate(prompts):
                    entry = {
                        "uid": f"{uid}_{i}",
                        "prompt": prompt,
                        "output": py_content,
                        "keywords": keywords,
                        "prompt_level": prompt_level
                    }
                    dataset_f.write(json.dumps(entry, ensure_ascii=False) + '\n')
                    dataset_f.flush()  # Ensure writes are committed
                successful_pairs += 1
                print(f"Paired {relative_path} (UID: {uid}) successfully with {len(prompts)} prompts")
            print(f"File exists: {os.path.exists(DATASET_FILE)}")
    except Exception as e:
        print(f"Error writing to {DATASET_FILE}: {e}")
        return
    
    try:
        with open(LOG_FILE, 'w', encoding='utf-8') as log_f:
            if missing_files:
                log_f.write("Missing or unreadable files:\n" + "\n".join(missing_files) + "\n\n")
            if invalid_prompts:
                log_f.write("Files with invalid prompts:\n" + "\n".join(invalid_prompts))
            log_f.write("No issues found" if not (missing_files or invalid_prompts) else "")
    except Exception as e:
        print(f"Error writing log file {LOG_FILE}: {e}")
    
    print(f"Total .txt files processed: {len(txt_files)}")
    print(f"Successful pairs: {successful_pairs}")
    print(f"Missing or unreadable files: {len(missing_files)}")
    print(f"Files with invalid prompts: {len(invalid_prompts)}")
    print(f"Dataset saved to: {DATASET_FILE}")

def main():
    parser = argparse.ArgumentParser(description="Create dataset with selected prompt levels.")
    parser.add_argument('--levels', choices=['abstract', 'beginner', 'intermediate', 'expert', 'combined'],
                        default='expert', help="Prompt levels to include (default: combined)")
    args = parser.parse_args()
    
    levels = [args.levels] if args.levels != 'combined' else ['combined']
    create_dataset(levels)

if __name__ == "__main__":
    main()