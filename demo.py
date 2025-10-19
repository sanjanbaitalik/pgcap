"""
Simple demo script for PGCap framework.
Run this to test the framework on a single image.
"""

import torch
from PIL import Image
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Import PGCap components
from pgcap_framework import PGCapFramework


def visualize_results(image, initial_caption, final_caption, hallucination_mask, output_path=None):
    """
    Visualize the PGCap results with initial and final captions.
    
    Args:
        image: PIL Image
        initial_caption: Initial caption with hallucinations
        final_caption: Corrected caption
        hallucination_mask: Binary mask indicating hallucinations
        output_path: Path to save visualization
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Display image
    axes[0].imshow(image)
    axes[0].axis('off')
    axes[0].set_title('Input Image', fontsize=14, fontweight='bold')
    
    # Display captions
    axes[1].axis('off')
    
    # Initial caption with highlighted hallucinations
    tokens = initial_caption.split()
    highlighted_text = []
    for i, (token, is_hal) in enumerate(zip(tokens, hallucination_mask)):
        if is_hal:
            highlighted_text.append(f"[{token}]")  # Mark hallucinated tokens
        else:
            highlighted_text.append(token)
    
    initial_text = " ".join(highlighted_text)
    
    caption_text = (
        f"Initial Caption (hallucinations in brackets):\n"
        f"{initial_text}\n\n"
        f"Number of hallucinations: {sum(hallucination_mask)}\n\n"
        f"Final Corrected Caption:\n"
        f"{final_caption}"
    )
    
    axes[1].text(0.1, 0.5, caption_text, 
                fontsize=12, 
                verticalalignment='center',
                wrap=True,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {output_path}")
    else:
        plt.show()
    
    plt.close()


def load_demo_model(model_name: str, device: str):
    """
    Load a demo model for testing.
    For demonstration, this uses a simplified version.
    """
    print(f"Loading {model_name}...")
    
    # For demo purposes, you would load the actual model here
    # This is a placeholder
    class DemoLVLM:
        """Demo LVLM for testing without actual model weights."""
        def __init__(self, device):
            self.device = device
            
        def encode_images(self, images):
            # Return dummy embeddings
            return torch.randn(1, 256, 768).to(self.device)
        
        def generate(self, embeddings, **kwargs):
            # Return dummy output
            from types import SimpleNamespace
            
            # Dummy caption tokens
            dummy_tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
            dummy_logits = torch.randn(1, 10, 50257)  # Dummy logits
            
            output = SimpleNamespace()
            output.sequences = dummy_tokens
            output.scores = [dummy_logits[:, i, :] for i in range(10)]
            
            return output
        
        class tokenizer:
            @staticmethod
            def decode(tokens, skip_special_tokens=True):
                # Return dummy caption
                return "A cat sitting on a couch with a dog standing nearby"
        
        class image_processor:
            @staticmethod
            def preprocess(image, return_tensors='pt'):
                # Return dummy processed image
                import torchvision.transforms as transforms
                transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                ])
                return {'pixel_values': transform(image).unsqueeze(0)}
    
    print("Note: Using demo model. For actual inference, load a real LVLM.")
    return DemoLVLM(device)


def main():
    parser = argparse.ArgumentParser(description='PGCap Demo')
    parser.add_argument('--image', type=str, required=True,
                       help='Path to input image')
    parser.add_argument('--model', type=str, default='demo',
                       choices=['demo', 'llava-1.5-7b', 'instructblip-vicuna-7b'],
                       help='Model to use')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device (cuda or cpu)')
    parser.add_argument('--threshold', type=float, default=0.35,
                       help='Groundedness threshold')
    parser.add_argument('--output', type=str, default=None,
                       help='Path to save output visualization')
    parser.add_argument('--verbose', action='store_true',
                       help='Print detailed information')
    
    args = parser.parse_args()
    
    # Check device availability
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'
    
    print("="*80)
    print("PGCap Demo: Visually-Faithful Image Captioning")
    print("="*80)
    
    # Load image
    print(f"\nLoading image: {args.image}")
    try:
        image = Image.open(args.image).convert('RGB')
        print(f"Image size: {image.size}")
    except Exception as e:
        print(f"Error loading image: {e}")
        return
    
    # Load model
    if args.model == 'demo':
        base_lvlm = load_demo_model(args.model, args.device)
    else:
        # Load actual model
        print(f"Loading actual model: {args.model}")
        print("Note: This requires the model to be properly installed")
        # Implementation would go here
        base_lvlm = load_demo_model('demo', args.device)
    
    # Initialize PGCap
    print("\nInitializing PGCap framework...")
    try:
        pgcap = PGCapFramework(
            base_lvlm=base_lvlm,
            groundedness_threshold=args.threshold,
            top_k_percentile=10.0,
            lora_rank=8,
            lora_alpha=16,
            device=args.device
        )
        print("✓ PGCap initialized successfully")
    except Exception as e:
        print(f"Error initializing PGCap: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return
    
    # Generate caption
    print("\nGenerating caption...")
    try:
        result = pgcap(image, return_intermediate=True)
        
        print("\n" + "-"*80)
        print("RESULTS")
        print("-"*80)
        print(f"\nInitial Caption: {result['initial_caption']}")
        print(f"Number of Hallucinations Detected: {result['num_hallucinations']}")
        print(f"Hallucination Mask: {result['hallucination_mask']}")
        print(f"\nFinal Corrected Caption: {result['final_caption']}")
        print("-"*80)
        
        # Visualize
        print("\nGenerating visualization...")
        output_path = args.output if args.output else 'demo_output.png'
        visualize_results(
            image=image,
            initial_caption=result['initial_caption'],
            final_caption=result['final_caption'],
            hallucination_mask=result['hallucination_mask'],
            output_path=output_path
        )
        
    except Exception as e:
        print(f"\nError during caption generation: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return
    
    print("\n✓ Demo completed successfully!")
    print("="*80)


if __name__ == "__main__":
    main()
