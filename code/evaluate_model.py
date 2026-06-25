"""
Evaluate the fine-tuned SinDiffusion model by comparing generated images.
"""

import os
import argparse
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as T
from tqdm import tqdm
from datetime import datetime

# First try to import from the local path, then fall back to the added PYTHONPATH
try:
    from guided_diffusion import dist_util, logger
    from guided_diffusion.script_util import (
        model_and_diffusion_defaults,
        create_model_and_diffusion,
        add_dict_to_argparser,
        args_to_dict,
    )
except ImportError:
    # Try with sinDiffusion prefix
    import sys
    if os.path.exists("sinDiffusion"):
        sys.path.append("sinDiffusion")
    
    from guided_diffusion import dist_util, logger
    from guided_diffusion.script_util import (
        model_and_diffusion_defaults,
        create_model_and_diffusion,
        add_dict_to_argparser,
        args_to_dict,
    )

# Import metrics
try:
    import lpips
    from skimage.metrics import structural_similarity as ssim
    from skimage.metrics import peak_signal_noise_ratio as psnr
    from pytorch_fid import fid_score
    METRICS_AVAILABLE = True
except ImportError:
    print("Some metrics libraries not available. Install with:")
    print("pip install lpips scikit-image pytorch-fid")
    METRICS_AVAILABLE = False

try:
    from transformers import CLIPTokenizer, CLIPProcessor, CLIPModel
    CLIP_AVAILABLE = True
except ImportError:
    print("CLIP not available. Install with: pip install transformers")
    CLIP_AVAILABLE = False


def load_model(args):
    """Load the diffusion model from a checkpoint."""
    logger.log("Creating model and diffusion...")
    model, diffusion = create_model_and_diffusion(
        **args_to_dict(args, model_and_diffusion_defaults().keys())
    )
    model.load_state_dict(
        dist_util.load_state_dict(args.model_path, map_location="cpu")
    )
    model.to(dist_util.dev())
    
    if args.use_fp16:
        model.convert_to_fp16()
    model.eval()
    
    return model, diffusion


def tokenize_prompts(prompts, device):
    """Tokenize text prompts using CLIP tokenizer."""
    if not CLIP_AVAILABLE:
        raise ImportError("CLIP is required for text guidance")
    
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    
    tokens = tokenizer(
        prompts,
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt"
    )
    
    return tokens.input_ids.to(device), tokens.attention_mask.to(device)


def generate_images(model, diffusion, text_tokens, text_mask, args):
    """Generate images from text prompts."""
    logger.log("Generating images...")
    
    model_kwargs = {
        "text_tokens": text_tokens,
        "text_mask": text_mask
    }
    
    # Adjust guidance scale if specified
    if args.guidance_scale > 0:
        model_kwargs["guidance_scale"] = torch.tensor([args.guidance_scale]).to(dist_util.dev())
    
    # Sample from the model
    sample_fn = (
        diffusion.p_sample_loop if not args.use_ddim else diffusion.ddim_sample_loop
    )
    
    samples = sample_fn(
        model,
        (len(text_tokens), 3, args.image_size, args.image_size),
        clip_denoised=args.clip_denoised,
        model_kwargs=model_kwargs,
        device=dist_util.dev(),
        progress=True,
    )
    
    # Convert to numpy images
    images = []
    for sample in samples:
        # Normalize to [0, 1]
        sample = ((sample + 1) * 127.5).clamp(0, 255).to(torch.uint8)
        sample = sample.permute(1, 2, 0).contiguous().cpu().numpy()
        images.append(sample)
    
    return images


def calculate_metrics(images, prompts):
    """Calculate metrics between generated images."""
    results = {}
    
    if not METRICS_AVAILABLE:
        logger.log("Metrics libraries not available. Skipping metric calculation.")
        return results
    
    # Convert images to tensors for LPIPS
    transform = T.ToTensor()
    image_tensors = [transform(Image.fromarray(img)) for img in images]
    
    # LPIPS
    logger.log("Calculating LPIPS...")
    lpips_model = lpips.LPIPS(net='alex').to(dist_util.dev())
    lpips_values = []
    
    # Calculate LPIPS between all pairs
    for i in range(len(images)):
        for j in range(i+1, len(images)):
            img1 = image_tensors[i].unsqueeze(0).to(dist_util.dev()) * 2 - 1  # Scale to [-1, 1]
            img2 = image_tensors[j].unsqueeze(0).to(dist_util.dev()) * 2 - 1
            lpips_val = lpips_model(img1, img2).item()
            lpips_values.append(lpips_val)
    
    results["lpips_mean"] = np.mean(lpips_values)
    results["lpips_std"] = np.std(lpips_values)
    
    # SSIM and PSNR
    logger.log("Calculating SSIM and PSNR...")
    ssim_values = []
    psnr_values = []
    
    for i in range(len(images)):
        for j in range(i+1, len(images)):
            # Convert to grayscale for SSIM
            img1_gray = np.mean(images[i], axis=2)
            img2_gray = np.mean(images[j], axis=2)
            
            ssim_val = ssim(img1_gray, img2_gray, data_range=255)
            psnr_val = psnr(images[i], images[j], data_range=255)
            
            ssim_values.append(ssim_val)
            psnr_values.append(psnr_val)
    
    results["ssim_mean"] = np.mean(ssim_values)
    results["ssim_std"] = np.std(ssim_values)
    results["psnr_mean"] = np.mean(psnr_values)
    results["psnr_std"] = np.std(psnr_values)
    
    # CLIP similarity
    if CLIP_AVAILABLE:
        logger.log("Calculating CLIP similarity...")
        clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(dist_util.dev())
        clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        
        # Process images with CLIP
        pil_images = [Image.fromarray(img) for img in images]
        processed_images = clip_processor(images=pil_images, return_tensors="pt").to(dist_util.dev())
        
        # Process text prompts with CLIP
        processed_text = clip_processor(text=prompts, return_tensors="pt", padding=True).to(dist_util.dev())
        
        # Calculate similarities
        with torch.no_grad():
            image_features = clip_model.get_image_features(**processed_images)
            text_features = clip_model.get_text_features(**processed_text)
            
            # Normalize features
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            
            # Calculate similarities
            similarities = 100 * (image_features @ text_features.T)
            
        # Store results
        results["clip_similarities"] = similarities.cpu().numpy().tolist()
        results["clip_mean"] = float(similarities.mean().cpu().numpy())
    
    return results


def create_comparison_grid(images, prompts, metrics, args):
    """Create a grid visualization of generated images with metrics."""
    num_prompts = len(prompts)
    num_images = len(images)
    imgs_per_prompt = num_images // num_prompts
    
    # Create a grid with prompts as rows and generated images as columns
    fig, axes = plt.subplots(
        num_prompts, 
        imgs_per_prompt, 
        figsize=(4 * imgs_per_prompt, 4 * num_prompts)
    )
    
    # Handle single row or column case
    if num_prompts == 1:
        axes = [axes]
    if imgs_per_prompt == 1:
        axes = [[ax] for ax in axes]
    
    for i in range(num_prompts):
        for j in range(imgs_per_prompt):
            idx = i * imgs_per_prompt + j
            if idx < len(images):
                axes[i][j].imshow(images[idx])
                axes[i][j].set_title(f"Sample {j+1}")
                axes[i][j].axis("off")
    
    # Add row labels for prompts
    for i, prompt in enumerate(prompts):
        if len(prompt) > 40:
            prompt = prompt[:37] + "..."
        axes[i][0].set_ylabel(prompt, fontsize=12, rotation=0, labelpad=60, va="center", ha="right")
    
    # Add metrics as text
    if metrics:
        metrics_text = "\n".join([
            f"LPIPS: {metrics.get('lpips_mean', 'N/A'):.4f}±{metrics.get('lpips_std', 'N/A'):.4f}",
            f"SSIM: {metrics.get('ssim_mean', 'N/A'):.4f}±{metrics.get('ssim_std', 'N/A'):.4f}",
            f"PSNR: {metrics.get('psnr_mean', 'N/A'):.2f}±{metrics.get('psnr_std', 'N/A'):.2f}",
            f"CLIP: {metrics.get('clip_mean', 'N/A'):.2f}"
        ])
        plt.figtext(0.5, 0.01, metrics_text, ha="center", fontsize=12, 
                   bbox={"facecolor":"orange", "alpha":0.2, "pad":5})
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15)
    
    # Save the visualization
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(args.output_dir, f"comparison_grid_{timestamp}.png")
    plt.savefig(save_path)
    plt.close()
    
    logger.log(f"Saved comparison grid to {save_path}")


def evaluate_model(args):
    """Evaluate model on different text prompts."""
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Set up model
    model, diffusion = load_model(args)
    
    # Get prompts
    if args.prompt_file:
        with open(args.prompt_file, 'r') as f:
            prompts = [line.strip() for line in f.readlines() if line.strip()]
    elif args.prompts:
        prompts = args.prompts
    else:
        raise ValueError("Either --prompts or --prompt_file must be specified")
    
    logger.log(f"Evaluating with {len(prompts)} prompts")
    
    # Tokenize prompts
    all_text_tokens = []
    all_text_masks = []
    
    # Generate multiple samples per prompt
    samples_per_prompt = args.num_samples
    
    for prompt in prompts:
        text_tokens, text_mask = tokenize_prompts([prompt] * samples_per_prompt, dist_util.dev())
        all_text_tokens.append(text_tokens)
        all_text_masks.append(text_mask)
    
    # Generate images for all prompts
    all_images = []
    
    for i, (text_tokens, text_mask) in enumerate(zip(all_text_tokens, all_text_masks)):
        logger.log(f"Generating for prompt: {prompts[i]}")
        images = generate_images(model, diffusion, text_tokens, text_mask, args)
        all_images.extend(images)
        
        # Save individual images
        for j, img in enumerate(images):
            pil_img = Image.fromarray(img)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = os.path.join(args.output_dir, f"prompt_{i+1}_sample_{j+1}_{timestamp}.png")
            pil_img.save(save_path)
    
    # Expand prompts to match image count
    expanded_prompts = []
    for i, prompt in enumerate(prompts):
        expanded_prompts.extend([prompt] * samples_per_prompt)
    
    # Calculate metrics
    metrics = calculate_metrics(all_images, expanded_prompts)
    
    # Save metrics
    metrics_path = os.path.join(args.output_dir, f"metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    logger.log(f"Saved metrics to {metrics_path}")
    
    # Create comparison grid
    create_comparison_grid(all_images, prompts, metrics, args)
    
    logger.log("Evaluation complete!")


def create_argparser():
    defaults = dict(
        prompts=None,
        prompt_file="",
        clip_denoised=True,
        num_samples=2,
        batch_size=4,
        use_ddim=False,
        guidance_scale=7.5,
        model_path="",
        output_dir="evaluation",
        image_size=256,
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    args = create_argparser().parse_args()
    dist_util.setup_dist()
    logger.configure()
    evaluate_model(args) 