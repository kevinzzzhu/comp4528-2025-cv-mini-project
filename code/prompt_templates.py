"""
Generate test prompts for evaluating text-guided image generation.
"""
import os
import argparse
import json
from datetime import datetime

# Standard prompt templates to try with the model
PROMPT_TEMPLATES = {
    "basic": [
        "A photo of {subject}",
        "A beautiful photo of {subject}",
        "A high-quality photo of {subject}",
        "A clear image of {subject}"
    ],
    "style": [
        "A {style} painting of {subject}",
        "{subject} in {style} style",
        "A {style} artwork depicting {subject}",
        "{subject} in the style of {style}"
    ],
    "color": [
        "A {color} {subject}",
        "{subject} with {color} tones",
        "A {color}-tinted photo of {subject}",
        "{subject} in a {color} setting"
    ],
    "emotion": [
        "A {emotion} looking {subject}",
        "A {subject} that conveys {emotion}",
        "A {emotion} scene with {subject}",
        "{subject} with a {emotion} atmosphere"
    ],
    "perspective": [
        "A close-up of {subject}",
        "A wide-angle view of {subject}",
        "An aerial view of {subject}",
        "A side view of {subject}"
    ]
}

# Style options for fill-in templates
STYLE_OPTIONS = [
    "impressionist", "watercolor", "oil painting", "sketch", 
    "digital art", "realistic", "minimalist", "abstract"
]

# Color options for fill-in templates
COLOR_OPTIONS = [
    "red", "blue", "green", "yellow", "purple", "orange",
    "warm", "cool", "vibrant", "muted", "pastel", "monochrome"
]

# Emotion options for fill-in templates
EMOTION_OPTIONS = [
    "happy", "sad", "peaceful", "dramatic", "mysterious",
    "serene", "melancholic", "joyful", "energetic", "calm"
]

def generate_prompt_list(subject, output_file=None):
    """Generate a list of prompts for a given subject."""
    prompts = []
    
    # Add basic prompts
    for template in PROMPT_TEMPLATES["basic"]:
        prompts.append(template.format(subject=subject))
    
    # Add style prompts
    for template in PROMPT_TEMPLATES["style"]:
        for style in STYLE_OPTIONS[:3]:  # Limit to 3 styles to avoid too many prompts
            prompts.append(template.format(subject=subject, style=style))
    
    # Add color prompts
    for template in PROMPT_TEMPLATES["color"]:
        for color in COLOR_OPTIONS[:3]:  # Limit to 3 colors
            prompts.append(template.format(subject=subject, color=color))
    
    # Add emotion prompts
    for template in PROMPT_TEMPLATES["emotion"]:
        for emotion in EMOTION_OPTIONS[:3]:  # Limit to 3 emotions
            prompts.append(template.format(subject=subject, emotion=emotion))
    
    # Add perspective prompts
    for template in PROMPT_TEMPLATES["perspective"]:
        prompts.append(template.format(subject=subject))
    
    # Save to file if output_file is specified
    if output_file:
        with open(output_file, 'w') as f:
            for prompt in prompts:
                f.write(prompt + '\n')
        print(f"Saved {len(prompts)} prompts to {output_file}")
    
    return prompts

def main():
    parser = argparse.ArgumentParser(description="Generate test prompts for text-guided image generation")
    parser.add_argument("--subject", type=str, required=True, help="The main subject for the prompts")
    parser.add_argument("--output", type=str, default=None, help="Output file to save prompts, one per line")
    parser.add_argument("--count", type=int, default=10, help="Maximum number of prompts to generate")
    
    args = parser.parse_args()
    
    if not args.output:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = f"prompts_{timestamp}.txt"
    
    prompts = generate_prompt_list(args.subject, args.output)
    
    # Print some examples
    print("\nGenerated prompt examples:")
    for i, prompt in enumerate(prompts[:args.count]):
        print(f"{i+1}. \"{prompt}\"")
    
    print(f"\nTotal prompts generated: {len(prompts)}")
    print(f"For more, check the full list in: {args.output}")

if __name__ == "__main__":
    main() 