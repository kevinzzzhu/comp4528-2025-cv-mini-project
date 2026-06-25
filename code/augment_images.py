import os
import torch
import torchvision.transforms as transforms
from torchvision.transforms import functional as F
from PIL import Image
import numpy as np
import argparse
import random
import matplotlib.pyplot as plt
import json
from datetime import datetime

def create_output_dir(output_dir):
    """Create output directory if it doesn't exist."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")

def load_image(image_path):
    """Load an image from path."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at {image_path}")
    return Image.open(image_path).convert('RGB')

def visualize_augmentations(original_image, augmented_images, output_dir):
    """Create a grid visualization of the original and augmented images."""
    num_images = len(augmented_images) + 1
    cols = min(5, num_images)
    rows = (num_images + cols - 1) // cols
    
    plt.figure(figsize=(cols * 3, rows * 3))
    
    # Show original image
    plt.subplot(rows, cols, 1)
    plt.imshow(original_image)
    plt.title("Original")
    plt.axis('off')
    
    # Show augmented images
    for i, (title, img, _) in enumerate(augmented_images):
        plt.subplot(rows, cols, i + 2)
        plt.imshow(img)
        plt.title(title)
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "augmentation_visualization.png"))
    plt.close()

def generate_caption(augmentation_type, augmentation_param, base_description="A photo"):
    """Generate a descriptive caption based on the applied augmentation."""
    captions = {
        "rotate": [
            f"{base_description} tilted {abs(augmentation_param):.1f} degrees {'clockwise' if augmentation_param < 0 else 'counterclockwise'}",
            f"{base_description} rotated slightly {'to the left' if augmentation_param > 0 else 'to the right'}",
            f"A {'clockwise' if augmentation_param < 0 else 'counterclockwise'} rotated {base_description.lower()}"
        ],
        "crop": [
            f"A close-up view of {base_description.lower()}",
            f"A zoomed in section of {base_description.lower()}",
            f"A detail from {base_description.lower()}"
        ],
        "color": [
            f"{base_description} with {'enhanced' if augmentation_param > 0 else 'muted'} colors",
            f"{base_description} with {'vibrant' if augmentation_param > 0 else 'subtle'} tones",
            f"A {'bright' if augmentation_param > 0 else 'soft'} colored version of {base_description.lower()}"
        ],
        "perspective": [
            f"{base_description} seen from a different angle",
            f"{base_description} with altered perspective",
            f"A warped view of {base_description.lower()}"
        ],
        "blur": [
            f"A slightly blurred {base_description.lower()}",
            f"{base_description} with soft focus",
            f"A dreamy version of {base_description.lower()}"
        ],
        "flip": [
            f"A horizontally flipped {base_description.lower()}",
            f"{base_description} mirrored horizontally",
            f"A mirrored version of {base_description.lower()}"
        ]
    }
    
    # Choose a random caption template from the options
    templates = captions.get(augmentation_type, [f"A modified version of {base_description.lower()}"])
    return random.choice(templates)

def apply_augmentations(image_path, output_dir, base_description="A photo", num_per_type=5, sindiffusion_format=True):
    """
    Apply various augmentations to a single image and save the results with captions.
    
    Args:
        image_path: Path to the input image
        output_dir: Directory to save augmented images
        base_description: Base text description of the image
        num_per_type: Number of variations to create for each augmentation type
        sindiffusion_format: Whether to use the SinDiffusion directory structure
    """
    # Create output directory
    create_output_dir(output_dir)
    
    # Create images and metadata directories if using SinDiffusion format
    if sindiffusion_format:
        images_dir = os.path.join(output_dir, "images")
        create_output_dir(images_dir)
    else:
        images_dir = output_dir
    
    # Load the image
    image = load_image(image_path)
    
    # Get original image size for SinDiffusion
    width, height = image.size
    
    # Save the original image
    image_filename = os.path.basename(image_path)
    base_name, ext = os.path.splitext(image_filename)
    original_path = os.path.join(images_dir, f"{base_name}_original{ext}")
    image.save(original_path)
    print(f"Saved original image to {original_path}")
    
    augmented_images = []
    captions_data = {}
    
    # Add original image caption
    captions_data[f"{base_name}_original{ext}"] = base_description
    
    # 1. Rotation augmentations
    for i in range(num_per_type):
        angle = random.uniform(-30, 30)
        rotated_img = F.rotate(image, angle)
        filename = f"{base_name}_rotate_{i}{ext}"
        output_path = os.path.join(images_dir, filename)
        rotated_img.save(output_path)
        
        caption = generate_caption("rotate", angle, base_description)
        captions_data[filename] = caption
        
        augmented_images.append((f"Rotate {angle:.1f}°", rotated_img, caption))
        print(f"Saved rotated image to {output_path}")
    
    # 2. Random crop augmentations
    for i in range(num_per_type):
        # Random crop between 70% and 90% of original size
        scale = random.uniform(0.7, 0.9)
        width, height = image.size
        crop_width, crop_height = int(width * scale), int(height * scale)
        
        # Random position
        left = random.randint(0, width - crop_width)
        top = random.randint(0, height - crop_height)
        
        cropped_img = F.crop(image, top, left, crop_height, crop_width)
        # Resize back to original size for better comparison
        cropped_img = F.resize(cropped_img, (height, width))
        filename = f"{base_name}_crop_{i}{ext}"
        output_path = os.path.join(images_dir, filename)
        cropped_img.save(output_path)
        
        caption = generate_caption("crop", scale, base_description)
        captions_data[filename] = caption
        
        augmented_images.append((f"Crop {scale:.2f}", cropped_img, caption))
        print(f"Saved cropped image to {output_path}")
    
    # 3. Color jitter augmentations (brightness, contrast, saturation, hue)
    for i in range(num_per_type):
        brightness = random.uniform(0.8, 1.2)
        contrast = random.uniform(0.8, 1.2)
        saturation = random.uniform(0.8, 1.2)
        hue = (0.0, 0.1)
        
        color_jitter = transforms.ColorJitter(
            brightness=brightness, contrast=contrast, saturation=saturation, hue=hue
        )
        jittered_img = color_jitter(image)
        filename = f"{base_name}_color_{i}{ext}"
        output_path = os.path.join(images_dir, filename)
        jittered_img.save(output_path)
        
        # Use saturation as parameter for caption
        caption = generate_caption("color", saturation-1.0, base_description)
        captions_data[filename] = caption
        
        augmented_images.append((f"Color {i+1}", jittered_img, caption))
        print(f"Saved color jittered image to {output_path}")
    
    # 4. Perspective transform augmentations
    for i in range(num_per_type):
        width, height = image.size
        startpoints = [(0, 0), (width - 1, 0), (0, height - 1), (width - 1, height - 1)]
        
        # Create random perspective distortion
        strength = 0.1
        endpoints = [
            (random.randint(0, int(width * strength)), 
             random.randint(0, int(height * strength))),
            (random.randint(width - int(width * strength), width - 1), 
             random.randint(0, int(height * strength))),
            (random.randint(0, int(width * strength)), 
             random.randint(height - int(height * strength), height - 1)),
            (random.randint(width - int(width * strength), width - 1), 
             random.randint(height - int(height * strength), height - 1))
        ]
        
        perspective_img = F.perspective(image, startpoints, endpoints)
        filename = f"{base_name}_perspective_{i}{ext}"
        output_path = os.path.join(images_dir, filename)
        perspective_img.save(output_path)
        
        caption = generate_caption("perspective", i, base_description)
        captions_data[filename] = caption
        
        augmented_images.append((f"Perspective {i+1}", perspective_img, caption))
        print(f"Saved perspective transformed image to {output_path}")
    
    # 5. Gaussian blur augmentations
    for i in range(num_per_type):
        blur_radius = random.uniform(0.5, 2.0)
        blur_transform = transforms.GaussianBlur(kernel_size=5, sigma=blur_radius)
        blurred_img = blur_transform(image)
        filename = f"{base_name}_blur_{i}{ext}"
        output_path = os.path.join(images_dir, filename)
        blurred_img.save(output_path)
        
        caption = generate_caption("blur", blur_radius, base_description)
        captions_data[filename] = caption
        
        augmented_images.append((f"Blur σ={blur_radius:.1f}", blurred_img, caption))
        print(f"Saved blurred image to {output_path}")
    
    # 6. Random horizontal flip
    for i in range(num_per_type):
        flipped_img = F.hflip(image)
        filename = f"{base_name}_hflip_{i}{ext}"
        output_path = os.path.join(images_dir, filename)
        flipped_img.save(output_path)
        
        caption = generate_caption("flip", 1, base_description)
        captions_data[filename] = caption
        
        augmented_images.append(("H-Flip", flipped_img, caption))
        print(f"Saved horizontally flipped image to {output_path}")
    
    # Create visualization
    visualize_augmentations(image, augmented_images, output_dir)
    print(f"Saved visualization to {os.path.join(output_dir, 'augmentation_visualization.png')}")
    
    # Save captions to JSON file
    captions_file = os.path.join(output_dir, "captions.json")
    with open(captions_file, 'w') as f:
        json.dump(captions_data, f, indent=2)
    print(f"Saved captions to {captions_file}")
    
    # Create metadata file for SinDiffusion
    if sindiffusion_format:
        metadata = {
            "original_image": image_path,
            "base_description": base_description,
            "image_size": {"width": width, "height": height},
            "augmentation_count": len(augmented_images) + 1,
            "creation_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "augmentation_types": ["rotation", "crop", "color", "perspective", "blur", "flip"]
        }
        metadata_file = os.path.join(output_dir, "metadata.json")
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"Saved metadata to {metadata_file}")
    
    print(f"Successfully created {len(augmented_images)} augmented images in {output_dir}")
    return captions_data

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create augmented images with captions for SinDiffusion fine-tuning")
    parser.add_argument("--image", type=str, required=True, help="Path to the input image")
    parser.add_argument("--output", type=str, default="augmented_dataset", 
                       help="Directory to save augmented images")
    parser.add_argument("--count", type=int, default=5, 
                       help="Number of variations to create for each augmentation type")
    parser.add_argument("--description", type=str, default="A photo", 
                       help="Base description of the image content")
    parser.add_argument("--sindiffusion", action="store_true", default=True,
                       help="Use SinDiffusion directory structure and format")
    
    args = parser.parse_args()
    
    apply_augmentations(args.image, args.output, args.description, args.count, args.sindiffusion) 