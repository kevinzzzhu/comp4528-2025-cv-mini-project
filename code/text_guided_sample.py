"""
Generate images from text prompts using a fine-tuned SinDiffusion model.
"""

import os
import math
import argparse
import random
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
import torchvision as tv
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt

# First try to import from the local path, then fall back to the added PYTHONPATH
try:
    from guided_diffusion import dist_util, logger
    from guided_diffusion.script_util import (
        NUM_CLASSES,
        model_and_diffusion_defaults,
        create_model_and_diffusion,
        add_dict_to_argparser,
        args_to_dict,
        adjust_scales2image
    )
except ImportError:
    # Try with sinDiffusion prefix
    import sys
    if os.path.exists("sinDiffusion"):
        sys.path.append("sinDiffusion")
    
    from guided_diffusion import dist_util, logger
    from guided_diffusion.script_util import (
        NUM_CLASSES,
        model_and_diffusion_defaults,
        create_model_and_diffusion,
        add_dict_to_argparser,
        args_to_dict,
        adjust_scales2image
    )

try:
    from transformers import CLIPTokenizer
except ImportError:
    print("Transformers library not found. Please install it with 'pip install transformers'")
    CLIPTokenizer = None


def main():
    args = create_argparser().parse_args()

    dist_util.setup_dist()
    logger.configure()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Set up tokenizer
    if CLIPTokenizer is None:
        raise ImportError("Transformers library is required for text guidance.")
    
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    
    # Process prompts
    if args.prompt_file:
        with open(args.prompt_file, 'r') as f:
            prompts = [line.strip() for line in f.readlines() if line.strip()]
    elif args.prompt:
        prompts = [args.prompt]
    else:
        raise ValueError("Either --prompt or --prompt_file must be specified")
    
    logger.log(f"Generating images for {len(prompts)} prompts...")
    
    # Create model and diffusion process
    logger.log("creating model and diffusion...")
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
    
    # Process each prompt
    for idx, prompt in enumerate(prompts):
        logger.log(f"Generating for prompt: {prompt}")
        
        # Tokenize the prompt
        tokens = tokenizer(
            prompt,
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt"
        )
        text_tokens = tokens.input_ids.to(dist_util.dev())
        text_mask = tokens.attention_mask.to(dist_util.dev())
        
        # Generate multiple samples for this prompt
        all_samples = []
        
        for sample_idx in range(args.num_samples):
            logger.log(f"Sampling {sample_idx+1}/{args.num_samples}")
            
            # Set up model input
            model_kwargs = {
                "text_tokens": text_tokens.repeat(args.batch_size, 1),
                "text_mask": text_mask.repeat(args.batch_size, 1)
            }
            
            # Adjust guidance scale if specified
            if args.guidance_scale > 0:
                model_kwargs["guidance_scale"] = torch.tensor([args.guidance_scale]).to(dist_util.dev())
            
            # Generate samples
            sample_fn = (
                diffusion.p_sample_loop if not args.use_ddim else diffusion.ddim_sample_loop
            )
            
            samples = sample_fn(
                model,
                (args.batch_size, 3, args.image_size, args.image_size),
                clip_denoised=args.clip_denoised,
                model_kwargs=model_kwargs,
                device=dist_util.dev(),
                progress=True,
            )
            
            # Process and save samples
            for i, sample in enumerate(samples):
                # Normalize to [0, 1]
                sample = ((sample + 1) * 127.5).clamp(0, 255).to(torch.uint8)
                sample = sample.permute(1, 2, 0).contiguous().cpu().numpy()
                
                # Convert to PIL Image
                image = Image.fromarray(sample)
                
                # Add caption if specified
                if args.add_caption:
                    image = add_caption_to_image(image, prompt)
                
                # Save the image
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"{idx+1:03d}_{sample_idx+1:02d}_{i+1:02d}_{timestamp}.png"
                save_path = os.path.join(args.output_dir, filename)
                image.save(save_path)
                
                all_samples.append((sample, prompt))
                logger.log(f"Saved sample to {save_path}")
        
        # Create a grid visualization
        create_grid_visualization(all_samples, idx+1, prompt, args.output_dir)
    
    logger.log("sampling complete")


def add_caption_to_image(image, caption):
    """Add the caption at the bottom of the image."""
    width, height = image.size
    
    # Create a new image with extra space for the caption
    new_height = height + 40
    new_image = Image.new("RGB", (width, new_height), (255, 255, 255))
    new_image.paste(image, (0, 0))
    
    # Add the caption
    draw = ImageDraw.Draw(new_image)
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except IOError:
        font = ImageFont.load_default()
    
    # Truncate long captions
    if len(caption) > 60:
        caption = caption[:57] + "..."
    
    # Draw the text
    text_width, text_height = draw.textsize(caption, font=font)
    position = ((width - text_width) // 2, height + (40 - text_height) // 2)
    draw.text(position, caption, fill=(0, 0, 0), font=font)
    
    return new_image


def create_grid_visualization(samples, prompt_idx, prompt, output_dir):
    """Create a grid visualization of samples for a prompt."""
    num_samples = len(samples)
    cols = min(4, num_samples)
    rows = (num_samples + cols - 1) // cols
    
    plt.figure(figsize=(cols * 4, rows * 4))
    
    for i, (sample, _) in enumerate(samples):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(sample)
        plt.title(f"Sample {i+1}")
        plt.axis("off")
    
    plt.suptitle(f"Prompt {prompt_idx}: {prompt}", fontsize=16)
    plt.tight_layout()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(output_dir, f"grid_{prompt_idx:03d}_{timestamp}.png")
    plt.savefig(save_path)
    plt.close()
    logger.log(f"Saved grid visualization to {save_path}")


def create_argparser():
    defaults = dict(
        prompt="",
        prompt_file="",
        clip_denoised=True,
        num_samples=4,
        batch_size=4,
        use_ddim=False,
        guidance_scale=7.5,
        model_path="",
        output_dir="outputs",
        add_caption=True,
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    main() 