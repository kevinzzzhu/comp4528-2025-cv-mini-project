"""
Fine-tune SinDiffusion for text-guided image generation.
"""

import argparse
import os
import math
import json
import random 
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision as tv
import numpy as np
from tqdm import tqdm

# First try to import from the local path, then fall back to the added PYTHONPATH
try:
    from guided_diffusion import dist_util, logger
    from guided_diffusion.image_datasets import load_data
    from guided_diffusion.resample import create_named_schedule_sampler
    from guided_diffusion.script_util import (
        model_and_diffusion_defaults,
        create_model_and_diffusion,
        args_to_dict,
        add_dict_to_argparser,
        adjust_scales2image
    )
    from guided_diffusion.train_util import TrainLoop, parse_resume_step_from_filename
except ImportError:
    # Try with sinDiffusion prefix
    import sys
    if os.path.exists("sinDiffusion"):
        sys.path.append("sinDiffusion")
    
    from guided_diffusion import dist_util, logger
    from guided_diffusion.image_datasets import load_data
    from guided_diffusion.resample import create_named_schedule_sampler
    from guided_diffusion.script_util import (
        model_and_diffusion_defaults,
        create_model_and_diffusion,
        args_to_dict,
        add_dict_to_argparser,
        adjust_scales2image
    )
    from guided_diffusion.train_util import TrainLoop, parse_resume_step_from_filename

class TextGuidedDataset:
    """Custom dataset for text-guided training with augmented images."""
    def __init__(
        self,
        data_dir,
        captions_file,
        image_size,
        class_cond=False,
        random_crop=False,
        random_flip=False,
    ):
        self.data_dir = data_dir
        self.image_size = image_size
        self.random_crop = random_crop
        self.random_flip = random_flip
        
        # Load image captions
        with open(captions_file, 'r') as f:
            self.captions = json.load(f)
        
        # Get list of image files
        self.image_files = []
        for root, _, files in os.walk(data_dir):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.image_files.append(os.path.join(root, file))
        
        # Filter image files to only include those with captions
        self.image_files = [img for img in self.image_files if os.path.basename(img) in self.captions]
        
        # Create tokenizer for text
        try:
            from transformers import CLIPTokenizer
            self.tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        except ImportError:
            print("Transformers library not found. Please install it with 'pip install transformers'")
            self.tokenizer = None
        
        print(f"Loaded dataset with {len(self.image_files)} images.")
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        """Get an image and its caption."""
        image_path = self.image_files[idx]
        caption = self.captions.get(os.path.basename(image_path), "")
        
        # Load and transform image
        pil_image = Image.open(image_path).convert("RGB")
        
        if self.random_crop:
            arr = random_crop_arr(pil_image, self.image_size)
        else:
            arr = center_crop_arr(pil_image, self.image_size)
        
        if self.random_flip and random.random() < 0.5:
            arr = arr[:, ::-1]
        
        arr = arr.astype(np.float32) / 127.5 - 1
        
        # Tokenize caption
        if self.tokenizer is not None:
            tokens = self.tokenizer(
                caption,
                padding="max_length",
                max_length=77,
                truncation=True,
                return_tensors="pt",
            )
            text_tokens = tokens.input_ids[0]
            text_mask = tokens.attention_mask[0]
        else:
            # Dummy tokenization if transformers not available
            text_tokens = torch.zeros(77, dtype=torch.long)
            text_mask = torch.zeros(77, dtype=torch.long)
        
        return {
            "image": np.transpose(arr, [2, 0, 1]),
            "text_tokens": text_tokens,
            "text_mask": text_mask,
            "caption": caption
        }

def center_crop_arr(pil_image, image_size):
    """Center crop PIL image to square."""
    width, height = pil_image.size
    if width == height:
        resized = pil_image.resize((image_size, image_size), Image.LANCZOS)
    elif width < height:
        resized = pil_image.resize((image_size, int(image_size * height / width)), Image.LANCZOS)
        crop_top = (resized.height - image_size) // 2
        resized = resized.crop((0, crop_top, image_size, crop_top + image_size))
    else:
        resized = pil_image.resize((int(image_size * width / height), image_size), Image.LANCZOS)
        crop_left = (resized.width - image_size) // 2
        resized = resized.crop((crop_left, 0, crop_left + image_size, image_size))
    return np.array(resized)

def random_crop_arr(pil_image, image_size):
    """Random crop PIL image to square."""
    width, height = pil_image.size
    min_dim = min(width, height)
    crop_size = min(min_dim, image_size)
    
    # Random crop position
    left = random.randint(0, width - crop_size)
    top = random.randint(0, height - crop_size)
    
    # Crop and resize
    cropped = pil_image.crop((left, top, left + crop_size, top + crop_size))
    resized = cropped.resize((image_size, image_size), Image.LANCZOS)
    return np.array(resized)

def collate_batch(batch):
    """Collate a batch of data."""
    image_batch = torch.tensor(np.stack([sample["image"] for sample in batch]), dtype=torch.float)
    text_tokens_batch = torch.stack([sample["text_tokens"] for sample in batch])
    text_mask_batch = torch.stack([sample["text_mask"] for sample in batch])
    captions = [sample["caption"] for sample in batch]
    
    return {
        "image": image_batch,
        "text_tokens": text_tokens_batch,
        "text_mask": text_mask_batch,
        "caption": captions
    }

def create_text_guided_dataloader(
    data_dir,
    captions_file,
    batch_size,
    image_size,
    class_cond=False,
    random_crop=False,
    random_flip=False,
):
    """Create a dataloader for text-guided training."""
    dataset = TextGuidedDataset(
        data_dir=data_dir,
        captions_file=captions_file,
        image_size=image_size,
        class_cond=class_cond,
        random_crop=random_crop,
        random_flip=random_flip,
    )
    
    dataloader = torch.utils.data.DataLoader(
        dataset, 
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_batch,
        num_workers=4
    )
    
    # Create a simple wrapper to mimic the load_data return format
    class DataLoaderWrapper:
        def __init__(self, dataloader):
            self.dataloader = dataloader
            self.iterator = iter(dataloader)
        
        def __iter__(self):
            return self
        
        def __next__(self):
            try:
                batch = next(self.iterator)
            except StopIteration:
                self.iterator = iter(self.dataloader)
                batch = next(self.iterator)
            
            # Construct cond dictionary with only tensor elements
            cond = {
                k: v for k, v in batch.items() 
                if k != "caption" and k != "image" # Exclude non-tensor or already returned items
            }
            
            return batch["image"], cond
    
    return DataLoaderWrapper(dataloader)

def main():
    args = create_argparser().parse_args()

    dist_util.setup_dist()
    logger.configure()

    # Check if data exists
    if not os.path.exists(args.data_dir):
        raise ValueError(f"Data directory {args.data_dir} does not exist")
    
    if not os.path.exists(args.text_captions):
        raise ValueError(f"Captions file {args.text_captions} does not exist")
    
    # Update CLIP embedding dimension and set context_dim
    args.text_embed_dim = 512  # CLIP embedding dimension
    args.context_dim = args.text_embed_dim # Set context_dim for UNetModel
    args.use_spatial_transformer = True # Ensure spatial transformer is used
    
    # Get the first image for scale adjustment
    image_files = []
    for root, _, files in os.walk(args.data_dir):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_files.append(os.path.join(root, file))
    
    if not image_files:
        raise ValueError(f"No images found in {args.data_dir}")
    
    real = tv.transforms.ToTensor()(Image.open(image_files[0]))[None]
    adjust_scales2image(real, args)

    logger.log("creating model and diffusion...")
    # Ensure all relevant args are passed, including context_dim and use_spatial_transformer
    model_and_diffusion_keys = set(model_and_diffusion_defaults().keys())
    model_args_dict = args_to_dict(args, model_and_diffusion_keys)
    
    model, diffusion = create_model_and_diffusion(**model_args_dict)
    model.to(dist_util.dev())
    schedule_sampler = create_named_schedule_sampler(args.schedule_sampler, diffusion)

    logger.log("creating data loader...")
    data = create_text_guided_dataloader(
        data_dir=args.data_dir,
        captions_file=args.text_captions,
        batch_size=args.batch_size,
        image_size=args.image_size,
        class_cond=args.class_cond,
        random_crop=False,
        random_flip=False,
    )

    logger.log("training...")
    TrainLoop(
        model=model,
        diffusion=diffusion,
        data=data,
        batch_size=args.batch_size,
        microbatch=args.microbatch,
        lr=args.lr,
        ema_rate=args.ema_rate,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        resume_checkpoint=args.resume_checkpoint,
        use_fp16=args.use_fp16,
        fp16_scale_growth=args.fp16_scale_growth,
        schedule_sampler=schedule_sampler,
        weight_decay=args.weight_decay,
        lr_anneal_steps=args.lr_anneal_steps,
    ).run_loop()


def create_argparser():
    defaults = dict(
        data_dir="",
        text_captions="",
        schedule_sampler="uniform",
        lr=5e-5,  # Lower learning rate for fine-tuning
        weight_decay=0.0,
        lr_anneal_steps=10000,  # Fewer steps for fine-tuning
        batch_size=8,
        microbatch=-1,  # -1 disables microbatches
        ema_rate="0.9999",  # comma-separated list of EMA values
        log_interval=10,
        save_interval=2000,
        resume_checkpoint="",
        use_fp16=False,
        fp16_scale_growth=1e-3,
        text_embed_dim=512,  # CLIP embedding dimension
        min_size=25,  # Added minimum size for image scaling
        scale_factor_init=0.75, # Added scale factor initialization
        max_size=256, # Added maximum size for image scaling
        nc_im=3, # Added number of image channels
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    main() 