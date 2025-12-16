"""
Standalone script to fix LLaVA dtype issues.
Run this BEFORE running train_and_evaluate.py
"""

import torch
from llava.model.builder import load_pretrained_model
from llava.mm_utils import get_model_name_from_path

def fix_llava_dtypes():
    """Load LLaVA and fix dtype inconsistencies."""
    print("="*80)
    print("FIXING LLAVA DTYPE ISSUES")
    print("="*80)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = "liuhaotian/llava-v1.5-7b"
    
    print(f"\n1. Loading LLaVA model from {model_path}...")
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=model_path,
        model_base=None,
        model_name=get_model_name_from_path(model_path),
        device=device
    )
    print("✓ Model loaded")
    
    print("\n2. Converting model components to float32...")
    
    # Get the base model
    if hasattr(model, 'model'):
        base_model = model.model
        print("  - Found wrapped model")
    else:
        base_model = model
        print("  - Using direct model reference")
    
    # Convert vision tower
    if hasattr(base_model, 'vision_tower'):
        print("  - Found vision_tower")
        vision_tower = base_model.vision_tower
        
        if hasattr(vision_tower, 'vision_tower'):
            print("    - vision_tower is wrapped, unwrapping...")
            vision_tower = vision_tower.vision_tower
        
        if hasattr(vision_tower, 'vision_model'):
            print("    - Converting vision_model to float32...")
            vision_tower.vision_model = vision_tower.vision_model.float()
        else:
            print("    - Converting vision_tower to float32...")
            vision_tower = vision_tower.float()
        
        print("  ✓ Vision tower converted to float32")
    else:
        print("  ✗ WARNING: vision_tower not found!")
    
    # Convert mm_projector
    if hasattr(base_model, 'mm_projector'):
        print("  - Found mm_projector")
        print("    - Converting mm_projector to float32...")
        base_model.mm_projector = base_model.mm_projector.float()
        print("  ✓ mm_projector converted to float32")
    else:
        print("  ✗ WARNING: mm_projector not found!")
    
    print("\n3. Verifying dtypes...")
    
    # Check vision tower dtype
    if hasattr(base_model, 'vision_tower'):
        vision_tower = base_model.vision_tower
        if hasattr(vision_tower, 'vision_tower'):
            vision_tower = vision_tower.vision_tower
        
        if hasattr(vision_tower, 'vision_model'):
            for name, param in list(vision_tower.vision_model.named_parameters())[:3]:
                print(f"  vision_model.{name}: {param.dtype}")
    
    # Check mm_projector dtype
    if hasattr(base_model, 'mm_projector'):
        for name, param in list(base_model.mm_projector.named_parameters())[:3]:
            print(f"  mm_projector.{name}: {param.dtype}")
    
    print("\n" + "="*80)
    print("DTYPE FIX COMPLETED")
    print("="*80)
    print("\nNOTE: This was a test run. The actual fix needs to be applied in")
    print("train_and_evaluate.py in the load_base_lvlm() function.")
    print("\nThe fix should convert vision_tower and mm_projector to float32")
    print("IMMEDIATELY after loading the model.")

if __name__ == "__main__":
    fix_llava_dtypes()
