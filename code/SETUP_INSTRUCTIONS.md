# Setting Up SinDiffusion for Text-Guided Fine-Tuning

This document provides instructions for setting up and running the SinDiffusion fine-tuning pipeline with text guidance.

## Prerequisites

- Python 3.8+ 
- PyTorch 1.12+
- CUDA-compatible GPU (recommended but not required)

## Installation

1. **Clone the SinDiffusion repository** (if you haven't already):
   ```bash
   git clone https://github.com/WeilunWang/SinDiffusion.git sinDiffusion
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Create __init__.py file** in the guided_diffusion directory:
   ```bash
   touch sinDiffusion/guided_diffusion/__init__.py
   ```

## Directory Structure

Your directory should look like:
```
code/
├── augment_images.py
├── train_text_guided.py
├── text_guided_sample.py
├── evaluate_model.py
├── prompt_templates.py
├── run_complete_workflow.sh
├── requirements.txt
├── sinDiffusion/         # SinDiffusion codebase
│   ├── guided_diffusion/ # Contains the core diffusion models
│   │   └── __init__.py   # Add this file to make it a package
│   ├── image_train.py
│   └── image_sample.py
```

## Running the Pipeline

The easiest way to run the full pipeline is using the provided shell script:

```bash
./run_complete_workflow.sh path/to/image.jpg "A descriptive caption for the image"
```

This will:
1. Generate augmented versions of your image
2. Create text captions for each augmentation
3. Fine-tune SinDiffusion on the augmented dataset
4. Generate test prompts based on your description
5. Generate images using the fine-tuned model
6. Evaluate the results

## Step-by-Step Usage

If you prefer to run each step individually:

### 1. Generate augmented dataset

```bash
python augment_images.py --image path/to/image.jpg --description "A description of your image" --output augmented_dataset
```

### 2. Fine-tune SinDiffusion

```bash
PYTHONPATH="./sinDiffusion:$PYTHONPATH" python train_text_guided.py \
  --data_dir augmented_dataset/images \
  --text_captions augmented_dataset/captions.json \
  --image_size 256 \
  --lr 5e-5 \
  --batch_size 4
```

### 3. Generate test prompts

```bash
python prompt_templates.py --subject "your image subject" --output prompts.txt
```

### 4. Generate images with text prompts

```bash
PYTHONPATH="./sinDiffusion:$PYTHONPATH" python text_guided_sample.py \
  --model_path path/to/checkpoint.pt \
  --prompt_file prompts.txt \
  --num_samples 2
```

### 5. Evaluate the model

```bash
PYTHONPATH="./sinDiffusion:$PYTHONPATH" python evaluate_model.py \
  --model_path path/to/checkpoint.pt \
  --prompt_file prompts.txt \
  --num_samples 2
```

## Troubleshooting

- **Module not found errors**: Make sure to set the `PYTHONPATH` environment variable to include the SinDiffusion directory.
- **CUDA out of memory**: Reduce batch size or image size in the training or sampling scripts.
- **MPI errors**: The MPI package is optional and can be commented out in requirements.txt. On macOS, you would need to install it with `brew install mpich` first if needed. 