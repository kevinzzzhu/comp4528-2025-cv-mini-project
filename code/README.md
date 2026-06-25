# Fine-tuning SinDiffusion with Augmented Images

This project explores the impact of fine-tuning the SinDiffusion model using augmentations of a single image paired with text descriptions. The goal is to test how effectively the model can learn from limited data and perform text-guided image generation tasks.

## Project Overview

SinDiffusion is a powerful diffusion model designed to learn from a single natural image. This project extends its capabilities by:

1. **Creating augmented training data** from a single image using various transformations
2. **Pairing augmented images with text descriptions** to enable text-conditioned generation
3. **Fine-tuning the SinDiffusion model** on this augmented dataset
4. **Testing text-guided image generation** capabilities with different prompts
5. **Analyzing how augmentation impacts** model performance and generation diversity

## Approach

### Phase 1: Data Preparation
- Generate augmented versions of a single input image using:
  - Geometric transformations (rotation, scaling, cropping)
  - Color adjustments (brightness, contrast, saturation)
  - Perspective shifts and minor distortions
- Create text descriptions for each augmented image
- Organize the augmented dataset for training

### Phase 2: Model Fine-tuning
- Fine-tune the SinDiffusion model with our augmented image-text pairs
- Monitor training progress and model convergence
- Save checkpoints for evaluation

### Phase 3: Evaluation
- Test text-guided image generation capabilities
- Evaluate generated image quality and diversity
- Compare results with the original SinDiffusion model
- Analyze the impact of different augmentation techniques

## Getting Started

### Prerequisites
- Python 3.8+
- PyTorch 1.11+
- CUDA-compatible GPU (recommended)

### Installation

1. Clone this repository:
```bash
git clone https://github.com/yourusername/fine-tuned-sindiffusion.git
cd fine-tuned-sindiffusion
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Dataset Preparation

To create an augmented dataset from a single image:

```bash
python augment_images.py --image path/to/your/image.jpg --output augmented_images --count 20
```

### Model Training

To fine-tune the SinDiffusion model:

```bash
python image_train.py --data_dir augmented_images --text_captions captions.json --lr 5e-5 --diffusion_steps 1000 --image_size 256 --batch_size 8
```

### Image Generation

To generate images using text prompts:

```bash
python image_sample.py --model_path path/to/model_checkpoint --prompt "Your text prompt here" --num_samples 4
```

./run_complete_workflow.sh ./jcsmr.jpg "A modern architectural building with reflective metallic surfaces, sharp geometric shapes, and extensive use of glass, identified as the John Curtin School of Medical Research. The building is located under a clear blue sky, with a broad staircase and open plaza in the foreground."

## Results

(This section will be populated as results become available)

## Acknowledgements

This project builds upon the [SinDiffusion](https://arxiv.org/abs/2211.12445) model by Wang et al. We thank the original authors for their valuable contribution.

## Citation

If you use SinDiffusion, please cite the original paper:
```
@article{wang2022sindiffusion,
  title={SinDiffusion: Learning a Diffusion Model from a Single Natural Image},
  author = {Wang, Weilun and Bao, Jianmin and Zhou, Wengang and Chen, Dongdong and Chen, Dong and Yuan, Lu and Li, Houqiang},
  journal={arXiv preprint arXiv:2211.12445},
  year={2022}
}
``` 