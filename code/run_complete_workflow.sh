#!/bin/bash
set -e

# Configuration
IMAGE_PATH="$1"
SUBJECT_DESCRIPTION="$2"
OUTPUT_DIR="sindiffusion_finetuned"
AUGMENT_DIR="augmented_dataset"
MODEL_PATH="$OUTPUT_DIR/checkpoints"
SINDIFFUSION_DIR="$(pwd)/sinDiffusion"

# Display usage if no arguments provided
if [ -z "$IMAGE_PATH" ] || [ -z "$SUBJECT_DESCRIPTION" ]; then
    echo "Usage: $0 <path_to_image> \"<subject_description>\""
    echo "Example: $0 ./example.jpg \"a beach sunset\""
    exit 1
fi

# Check if the image exists
if [ ! -f "$IMAGE_PATH" ]; then
    echo "Error: Image file not found at $IMAGE_PATH"
    exit 1
fi

# Check if SinDiffusion directory exists
if [ ! -d "$SINDIFFUSION_DIR" ]; then
    echo "Error: SinDiffusion directory not found at $SINDIFFUSION_DIR"
    exit 1
fi

echo "============================================="
echo "🖼️  Fine-tuning SinDiffusion Workflow"
echo "============================================="
echo "Input image: $IMAGE_PATH"
echo "Subject description: $SUBJECT_DESCRIPTION"
echo "SinDiffusion path: $SINDIFFUSION_DIR"
echo "============================================="

# Step 1: Generate augmented dataset
echo "Step 1: Creating augmented dataset..."
python augment_images.py --image "$IMAGE_PATH" --description "$SUBJECT_DESCRIPTION" --output "$AUGMENT_DIR" --count 10

# Step 2: Fine-tune SinDiffusion
echo -e "\nStep 2: Fine-tuning SinDiffusion model..."
mkdir -p "$OUTPUT_DIR"
# Add SinDiffusion to Python path before running
PYTHONPATH="$SINDIFFUSION_DIR:$PYTHONPATH" python train_text_guided.py \
    --data_dir "$AUGMENT_DIR/images" \
    --text_captions "$AUGMENT_DIR/captions.json" \
    --image_size 256 \
    --lr 5e-5 \
    --batch_size 4 \
    --diffusion_steps 1000 \
    --save_interval 1000 \
    --log_interval 100

# Step 3: Generate test prompts
echo -e "\nStep 3: Generating test prompts..."
python prompt_templates.py --subject "$SUBJECT_DESCRIPTION" --output "test_prompts.txt"

# Step 4: Generate images using the fine-tuned model
echo -e "\nStep 4: Generating images with text prompts..."
CHECKPOINT=$(ls -t $MODEL_PATH/ema_*.pt | head -n 1)
if [ -z "$CHECKPOINT" ]; then
    echo "Error: No checkpoint found in $MODEL_PATH"
    exit 1
fi

echo "Using checkpoint: $CHECKPOINT"
# Add SinDiffusion to Python path before running
PYTHONPATH="$SINDIFFUSION_DIR:$PYTHONPATH" python text_guided_sample.py \
    --model_path "$CHECKPOINT" \
    --prompt_file "test_prompts.txt" \
    --num_samples 2 \
    --output_dir "$OUTPUT_DIR/generated_images"

# Step 5: Evaluate the model
echo -e "\nStep 5: Evaluating the model..."
# Add SinDiffusion to Python path before running
PYTHONPATH="$SINDIFFUSION_DIR:$PYTHONPATH" python evaluate_model.py \
    --model_path "$CHECKPOINT" \
    --prompt_file "test_prompts.txt" \
    --num_samples 2 \
    --output_dir "$OUTPUT_DIR/evaluation"

echo -e "\n============================================="
echo "🎉 Workflow completed!"
echo "============================================="
echo "Generated images: $OUTPUT_DIR/generated_images"
echo "Evaluation results: $OUTPUT_DIR/evaluation"
echo "=============================================" 