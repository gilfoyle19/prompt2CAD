# prompt2CAD: Text-to-CAD Fine-tuning Dataset Generator

A comprehensive toolkit for converting DeepCAD tokenized CAD data into multi-level natural language prompts and corresponding CADQuery Python scripts, designed to create training datasets for fine-tuning language models to generate CAD code from text descriptions.

## Overview

This project bridges the gap between structured CAD data and natural language by:
- Converting DeepCAD-tokenized CAD operations into multi-level natural language prompts (Abstract, Beginner, Intermediate, Expert)
- Generating CADQuery Python scripts that implement the described CAD operations
- Creating paired datasets of prompts and scripts for language model fine-tuning
- Providing dataset analysis and preprocessing tools

**Key Use Cases:**
- Fine-tune transformer models (like Mistral) to generate CAD code from text prompts
- Create diverse training data at multiple difficulty/abstraction levels
- Analyze token distributions for optimal model training
- Preprocess and filter CAD design data for machine learning

## Project Structure

```
prompt2CAD/
├── README.md                  # This file
├── requirements.txt           # Python dependencies
└── scripts/
    ├── count_tokens.py        # Analyze token counts for prompts and outputs
    ├── create_dataset.py      # Build JSONL dataset from prompts and CADQuery scripts
    ├── deepcad_constants.py   # DeepCAD tokenization constants
    ├── geom_utils.py          # Geometric utilities for coordinate transformations
    ├── h5tocadquery.py        # (Deprecated) Convert h5 to CADQuery
    ├── h5toprompt-levels.py   # (Latest) Convert h5 to multi-level prompts
    ├── h5toprompt.py          # (v1) Initial h5 to prompt conversion
    ├── h5topromptv2.py        # (v2) Improved h5 to prompt conversion
    ├── h5topromptv3.py        # (v3) Latest h5 to prompt conversion with expert level
    ├── process_heic.py        # Process HEIC image files (auxiliary utility)
    └── subsample.py           # Subsample dataset with token constraints
```

## Installation

### Prerequisites
- Python 3.8+
- CUDA 12.8 (for GPU support with torch)
- Hugging Face account with API token (for accessing Mistral tokenizer)

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd prompt2CAD
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/Scripts/activate  # On Windows
# or
source venv/bin/activate      # On macOS/Linux
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Configure Hugging Face token (required for tokenizer access):
```bash
huggingface-cli login
# or set HF_TOKEN environment variable
```

## Dependencies

- **torch** (2.7.0+cu128): Deep learning framework with CUDA support
- **transformers** (≥4.38): Hugging Face transformers for model tokenization
- **peft** (≥0.7): Parameter-Efficient Fine-tuning library
- **datasets** (≥2.14): Hugging Face datasets library
- **accelerate** (≥0.27): Distributed training acceleration
- **bitsandbytes** (≥0.43): Quantization support
- **numpy**: Numerical computing
- **matplotlib**: Visualization
- **h5py**: HDF5 file reading (implicit dependency through h5 data processing)

## Dataset Pipeline

### 1. Data Source: DeepCAD H5 Files

The pipeline starts with DeepCAD-generated H5 files containing tokenized CAD operations in binary format. These files store sequences of CAD primitives:
- **LINE**: Line segment command
- **ARC**: Circular arc command
- **CIRCLE**: Circle command
- **EXTRUDE**: Extrusion operation
- **EOS/SOL**: End-of-sequence/Start-of-line markers

### 2. Prompt Generation (`h5topromptv3.py`)

Converts tokenized CAD sequences into multi-level natural language prompts:

```
Input: H5 file with tokenized CAD commands
   ↓
Processing:
   - Parse geometry tokens (lines, arcs, circles)
   - Extract sketch information (2D profiles)
   - Extract extrusion parameters (direction, depth, operations)
   - Generate descriptions at 4 difficulty levels
   ↓
Output: Text files with:
   - Abstract Prompt: High-level conceptual description
   - Beginner Prompt: Simple, detailed step-by-step instructions
   - Intermediate Prompt: Standard technical description
   - Expert Prompt: Detailed technical specification with parameters
   - Keywords: Relevant CAD and geometric terminology
```

### 3. CADQuery Script Generation

Generates executable CADQuery Python scripts that implement the design:
```python
# Example output
import cadquery as cq

def create_design():
    result = cq.Workplane("XY").box(10, 20, 5)
    result = result.edges("|Z").fillet(1)
    return result

shape = create_design()
```

### 4. Dataset Creation (`create_dataset.py`)

Combines prompts and scripts into a JSONL dataset for model training:

```bash
python scripts/create_dataset.py
```

**Output Format (JSONL):**
```json
{
  "uid": "unique_id_001",
  "prompt_level": "expert",
  "prompt": "Create a 3D rectangular block...",
  "output": "import cadquery as cq\ndef create_design():\n    ...",
  "keywords": ["extrude", "box", "rectangular"]
}
```

### 5. Token Analysis (`count_tokens.py`)

Analyzes token distribution using the Mistral-7B tokenizer:

```bash
python scripts/count_tokens.py
```

**Output (CSV):**
```
uid,prompt_level,prompt_tokens,output_tokens
001,expert,456,234
002,beginner,123,456
```

### 6. Dataset Subsampling (`subsample.py`)

Filters dataset to include only samples within token limits (for efficient fine-tuning):

```bash
python scripts/subsample.py
```

**Configuration:**
- `TOKEN_LIMIT`: 2048 (max combined prompt + output tokens)
- `SAMPLE_SIZE`: 10000 (target number of samples)
- Prioritizes samples with more keywords for better diversity

## Quick Start

### End-to-End Workflow

```bash
# Step 1: Generate prompts from H5 files
python scripts/h5topromptv3.py

# Step 2: Create dataset with prompts and scripts
python scripts/create_dataset.py

# Step 3: Analyze token distribution
python scripts/count_tokens.py

# Step 4: Subsample for training
python scripts/subsample.py
```

### Input/Output Directories

Configure these paths in each script:
```python
H5_VEC_FOLDER = 'deepcad_derived/data/cad_vec'       # Input H5 files
OUTPUT_PROMPT_DIR = 'deepcad_derived/data/prompts'   # Generated prompts
OUTPUT_SCRIPT_DIR = 'deepcad_derived/data/cadquery'  # Generated CADQuery scripts
DATASET_FILE = 'deepcad_derived/data/data_annotation/dataset.jsonl'
```

## Script Details

### `h5topromptv3.py` - Latest Prompt Generator
Converts tokenized CAD operations to expert-level prompts. Improvements over v1-v2:
- Accurate extraction of geometric constraints
- Complete extrusion parameter parsing
- Robust error handling
- Comprehensive keyword extraction

**Usage:**
```python
# Modify H5_VEC_FOLDER and UNQUANTIZE settings, then run:
python scripts/h5topromptv3.py
```

### `create_dataset.py` - Dataset Builder
Pairs prompts with CADQuery scripts into a training dataset.

**Features:**
- Extracts 5 prompt levels: Abstract, Beginner, Intermediate, Expert, Keywords
- Handles missing files gracefully
- Validates prompt-script pairs
- Supports random subsampling

**Configuration:**
```python
MAX_PAIRS = None  # Set to limit dataset size (e.g., 100 for testing)
```

### `count_tokens.py` - Token Analyzer
Analyzes token usage using Mistral-7B tokenizer.

**Output:**
- CSV with token counts per sample
- Enables informed decisions on data filtering

### `subsample.py` - Dataset Filter
Subsamples dataset with constraints.

**Configuration:**
```python
TOKEN_LIMIT = 2048      # Max tokens per sample
SAMPLE_SIZE = 10000     # Target number of samples
```

### `geom_utils.py` - Geometry Utilities
Coordinate transformation utilities from DeepCAD:
- Polar to Cartesian conversions
- Coordinate system transformations
- Sketch plane calculations

### `deepcad_constants.py` - DeepCAD Tokenization
Maps DeepCAD operation tokens to constants:
- LINE = 0
- ARC = 1
- CIRCLE = 2
- EXTRUDE = 5
- Operations: NewBodyFeatureOperation, JoinFeatureOperation, CutFeatureOperation, IntersectFeatureOperation

## Dataset Statistics

Typical dataset characteristics:
- **Size**: ~170,000+ CAD designs
- **Prompt Levels**: 4 (Abstract, Beginner, Intermediate, Expert)
- **Avg Prompt Tokens**: 100-300 (varies by level)
- **Avg Output Tokens**: 150-400
- **Keywords per Design**: 3-15

## Configuration & Customization

### Modifying Paths
Update directory paths in each script's header section:
```python
# For Windows
H5_VEC_FOLDER = 'deepcad_derived\\data\\cad_vec'
PROMPT_DIR = r'C:\path\to\prompts'

# For Linux/macOS
H5_VEC_FOLDER = 'deepcad_derived/data/cad_vec'
PROMPT_DIR = '/path/to/prompts'
```

### Adjusting Token Limits
In `subsample.py`:
```python
TOKEN_LIMIT = 4096  # Increase for larger models
SAMPLE_SIZE = 50000 # Adjust sample size
```

### Prompt Level Selection
In `create_dataset.py`, filter by prompt level:
```python
PROMPT_LEVELS = ['expert']  # Use only expert prompts
# or
PROMPT_LEVELS = ['abstract', 'beginner', 'intermediate', 'expert']
```

## Use Cases

### 1. Model Fine-tuning
Use generated datasets to fine-tune language models:
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import get_peft_model, LoraConfig

model = AutoModelForCausalLM.from_pretrained("mistralai/Mistral-7B-Instruct-v0.3")
# Load dataset from generated JSONL
# Apply LoRA configuration
# Train with Hugging Face Trainer
```

### 2. Dataset Analysis
Understand data characteristics:
```bash
python scripts/count_tokens.py
# Analyze output CSV for token distribution
```

### 3. Data Validation
Verify prompt-script correctness:
- Check generated CADQuery scripts for syntax errors
- Validate prompt quality at different levels
- Ensure keyword relevance

## Troubleshooting

### Missing H5 Files
- Verify `H5_VEC_FOLDER` path in scripts
- Ensure H5 files exist in the directory
- Check file permissions on Windows

### Tokenizer Authentication Error
```bash
# Set Hugging Face token
huggingface-cli login
# or set environment variable
export HF_TOKEN="your_token_here"
```

### Dataset Creation Issues
- Ensure prompt files exist before running `create_dataset.py`
- Check output directories have write permissions
- Verify script files match prompt files by UID

### Memory Issues with Large Datasets
- Reduce `SAMPLE_SIZE` in `subsample.py`
- Process dataset in batches
- Use `MAX_PAIRS` in `create_dataset.py` to limit size

## Performance Tips

1. **GPU Acceleration**: Ensure CUDA 12.8 is properly installed for faster processing
2. **Parallel Processing**: Consider adding multiprocessing for H5 file conversion (future enhancement)
3. **Token Caching**: Cache tokenizer results for repeated runs
4. **Disk Space**: Ensure adequate storage for intermediate outputs (~5-10GB for full dataset)

## Future Enhancements

- [ ] Parallel H5 file processing
- [ ] Support for additional CAD operations
- [ ] Automated prompt quality scoring
- [ ] Visualization tools for CAD designs
- [ ] Integration with other CAD formats (STEP, IGES)
- [ ] Web interface for dataset exploration

## Contributing

Contributions welcome! Please:
1. Test changes with sample datasets
2. Update documentation
3. Follow existing code style
4. Validate token counting with multiple tokenizers

## License

[Specify your license here]

## Citation

If you use this project in your research, please cite:
```bibtex
@software{prompt2cad2025,
  title={prompt2CAD: Text-to-CAD Fine-tuning Dataset Generator},
  author={[Your Name]},
  year={2025},
  note={GitHub: [repository-url]}
}
```

## References

- [DeepCAD](https://github.com/CyberAgentAILab/deepcad) - Original CAD tokenization approach
- [CADQuery](https://cadquery.readthedocs.io/) - Python CAD scripting library
- [Mistral-7B](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) - Language model for tokenization
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/) - Model training framework

## Support

For issues, questions, or feedback:
- Create an issue on GitHub
- Check existing documentation
- Review script comments for implementation details

---

**Last Updated**: March 2025
**Version**: 3.0 (Latest v3 scripts)
