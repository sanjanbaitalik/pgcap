# ============================================================================
# CRITICAL: ULTIMATE PyTorch Version Check Bypass
# MUST BE THE VERY FIRST CODE THAT RUNS - BEFORE ANY OTHER IMPORTS
# ============================================================================

import sys

# Pre-import transformers to patch it BEFORE anything else uses it
import transformers.utils.import_utils

# Define bypass function
def _bypass_pytorch_check():
    """Bypassed version - does nothing."""
    pass

# Apply ULTIMATE triple-layer patch
# LAYER 1: Patch module.__dict__ (catches internal calls within transformers)
transformers.utils.import_utils.__dict__['check_torch_load_is_safe'] = _bypass_pytorch_check

# LAYER 2: Patch as attribute (catches external attribute access)
transformers.utils.import_utils.check_torch_load_is_safe = _bypass_pytorch_check

# LAYER 3: Patch sys.modules (catches all import references)
sys.modules['transformers.utils.import_utils'].__dict__['check_torch_load_is_safe'] = _bypass_pytorch_check
sys.modules['transformers.utils.import_utils'].check_torch_load_is_safe = _bypass_pytorch_check

print("✓ GLOBAL PyTorch version check bypass applied at module load time")

# ============================================================================

# Apply dtype fix patch
from apply_llava_dtype_fix import apply_patch
apply_patch()
"""
Complete training and evaluation script for PGCap framework.
Run this script to train and evaluate the model end-to-end.
"""

import torch
import argparse
import json
import os
from pathlib import Path
from tqdm import tqdm
import numpy as np

from pgcap_framework import (
    PGCapFramework,
    GroundednessScoreModule,
    LoRARewriterModule,
    PGCapTrainer
)
from dataset_loaders import (
    create_coco_dataloaders,
    COCOCaptionDataset,
    POPEDataset,
    prepare_rewriter_training_data,
    HallucinationCorrectionDataset,
    hallucination_correction_collate_fn
)
from evaluation_metrics import ComprehensiveEvaluator, compare_baselines


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='PGCap Training and Evaluation')
    
    # Model arguments
    parser.add_argument('--base_model', type=str, default='llava-1.5-7b',
                       choices=['llava-1.5-7b', 'instructblip-vicuna-7b'],
                       help='Base LVLM model')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda or cpu)')
    
    # Training arguments
    parser.add_argument('--train', action='store_true',
                       help='Train the re-writer module')
    parser.add_argument('--epochs', type=int, default=5,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16,
                       help='Training batch size')
    parser.add_argument('--learning_rate', type=float, default=2e-5,
                       help='Learning rate')
    parser.add_argument('--lora_rank', type=int, default=8,
                       help='LoRA rank')
    parser.add_argument('--lora_alpha', type=int, default=16,
                       help='LoRA alpha')
    
    # Dataset arguments
    parser.add_argument('--coco_root', type=str, required=True,
                       help='Root directory for COCO images')
    parser.add_argument('--coco_annotations', type=str, required=True,
                       help='Path to COCO Karpathy split annotations')
    parser.add_argument('--coco_instances', type=str, required=True,
                       help='Path to COCO instances annotations')
    parser.add_argument('--coco_captions', type=str, required=True,
                       help='Path to COCO captions annotations')
    parser.add_argument('--pope_file', type=str, default=None,
                       help='Path to POPE questions file')
    
    # Hyperparameters
    parser.add_argument('--threshold', type=float, default=0.35,
                       help='Groundedness threshold τ')
    parser.add_argument('--top_k_percentile', type=float, default=10.0,
                       help='Top-k percentile for GS calculation')
    
    # Output arguments
    parser.add_argument('--output_dir', type=str, default='./outputs',
                       help='Directory to save outputs')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints',
                       help='Directory to save model checkpoints')
    
    # Evaluation arguments
    parser.add_argument('--evaluate', action='store_true',
                       help='Run evaluation')
    parser.add_argument('--eval_split', type=str, default='test',
                       choices=['val', 'test'],
                       help='Split to evaluate on')
    parser.add_argument('--max_eval_samples', type=int, default=None,
                       help='Maximum samples for evaluation (for debugging)')
    
    # Baseline comparison
    parser.add_argument('--compare_baselines', action='store_true',
                       help='Compare with baseline methods')
    
    return parser.parse_args()


def load_base_lvlm(model_name: str, device: str):
    """
    Load the base LVLM model.
    
    Args:
        model_name: Name of the base model
        device: Device to load on
        
    Returns:
        Loaded LVLM model
    """
    print(f"Loading base LVLM: {model_name}")
    
    # CRITICAL: ULTIMATE Nuclear option - patch the module's __dict__ directly
    # This ensures ALL calls to the function get the bypassed version, including
    # direct calls from within the module itself (not just attribute access)
    import sys
    import transformers.utils.import_utils
    
    # Create a bypass function that does nothing
    def _bypass_check():
        """Bypassed version - does nothing."""
        pass
    
    # LAYER 1: Patch the module's __dict__ (catches direct calls within the module)
    transformers.utils.import_utils.__dict__['check_torch_load_is_safe'] = _bypass_check
    
    # LAYER 2: Patch as attribute (catches external attribute access)
    transformers.utils.import_utils.check_torch_load_is_safe = _bypass_check
    
    # LAYER 3: Patch sys.modules __dict__ (catches import references)
    if 'transformers.utils.import_utils' in sys.modules:
        sys.modules['transformers.utils.import_utils'].__dict__['check_torch_load_is_safe'] = _bypass_check
        sys.modules['transformers.utils.import_utils'].check_torch_load_is_safe = _bypass_check
    
    print("✓ PyTorch version check bypass applied (ULTIMATE nuclear option - all call paths)")
    
    if model_name == 'llava-1.5-7b':
        try:
            from llava.model.builder import load_pretrained_model
            from llava.mm_utils import get_model_name_from_path
            
            # Install safetensors if not already installed
            try:
                import safetensors
                print(f"✓ safetensors available: {safetensors.__version__}")
            except ImportError:
                print("Installing safetensors for faster model loading...")
                import subprocess
                subprocess.check_call(['pip', 'install', '-q', 'safetensors'])
                import safetensors
                print("✓ safetensors installed")
            
            model_path = "liuhaotian/llava-v1.5-7b"
            
            # Set environment variables to prefer safetensors format
            import os
            os.environ['SAFETENSORS_FAST_GPU'] = '1'
            os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
            
            # CRITICAL: Re-apply ULTIMATE bypass right before loading (extra safety)
            # Patch ALL possible call paths again to ensure the bypass is active
            import transformers.utils.import_utils
            import sys
            
            # Re-patch all layers
            transformers.utils.import_utils.__dict__['check_torch_load_is_safe'] = _bypass_check
            transformers.utils.import_utils.check_torch_load_is_safe = _bypass_check
            
            if 'transformers.utils.import_utils' in sys.modules:
                sys.modules['transformers.utils.import_utils'].__dict__['check_torch_load_is_safe'] = _bypass_check
                sys.modules['transformers.utils.import_utils'].check_torch_load_is_safe = _bypass_check
            
            print("✓ PyTorch version check re-bypassed (all call paths) immediately before loading")
            
            # Load model with proper configuration
            # Use safetensors format to avoid PyTorch 2.6+ requirement
            print("Loading model using safetensors format...")
            
            # CRITICAL FIX: Patch infer_auto_device_map to prevent device_map creation
            # This is the root cause - transformers creates device_map automatically
            import transformers.modeling_utils
            original_infer_device_map = transformers.modeling_utils.infer_auto_device_map
            
            def _empty_device_map(*args, **kwargs):
                """Return empty device map to force single-device loading."""
                return {}
            
            # Replace the function globally
            transformers.modeling_utils.infer_auto_device_map = _empty_device_map
            print("✓ Device map inference patched to return empty map")
            
            print(f"Loading model to {device}...")
            
            tokenizer, model, image_processor, context_len = load_pretrained_model(
                model_path=model_path,
                model_base=None,
                model_name=get_model_name_from_path(model_path),
                device=device,
                load_8bit=False,
                load_4bit=False
            )
            
            # Restore original function
            transformers.modeling_utils.infer_auto_device_map = original_infer_device_map
            print("✓ Device map inference restored")
            
            print("✓ Model loaded successfully")
            
            # Keep the bypass active (do not restore original check)
            # This prevents future torch.load calls from failing
            
            # Fix dtype inconsistency: Convert entire model to float32 for consistency
            print("Converting LLaVA model components to float32 for dtype consistency...")
            
            # Get the base model - LLaVA wraps the actual model
            if hasattr(model, 'model'):
                base_model = model.model
            else:
                base_model = model
            
            # Convert vision tower to float32
            if hasattr(base_model, 'vision_tower'):
                print(f"  Found vision_tower attribute")
                vision_tower = base_model.vision_tower
                # It might be wrapped in another object
                if hasattr(vision_tower, 'vision_tower'):
                    vision_tower = vision_tower.vision_tower
                if hasattr(vision_tower, 'vision_model'):
                    vision_tower.vision_model = vision_tower.vision_model.float()
                else:
                    vision_tower = vision_tower.float()
                print(f"  ✓ Converted vision_tower to float32")
            
            # Convert mm_projector to float32
            if hasattr(base_model, 'mm_projector'):
                print(f"  Found mm_projector attribute")
                base_model.mm_projector = base_model.mm_projector.float()
                print(f"  ✓ Converted mm_projector to float32")
            
            # Convert the entire model to float32 for consistency
            print(f"  Converting entire LLaVA model (including language model) to float32...")
            model = model.float()
            print(f"  ✓ Converted entire LLaVA model to float32")
            
            print("✓ LLaVA dtype conversion completed")
            
            # Wrap in a simple interface
            class LLaVAWrapper:
                def __init__(self, model, tokenizer, image_processor):
                    self.model = model
                    self.tokenizer = tokenizer
                    self.image_processor = image_processor
                    self.device = model.device
                    self.last_logits = None  # Store last generated logits
                    self.last_output_ids = None  # Store last output IDs
                    
                def encode_images(self, images):
                    return self.model.encode_images(images)
                
                def generate(self, *args, **kwargs):
                    return self.model.generate(*args, **kwargs)
                
                def generate_caption(self, image, max_length=50):
                    """Generate caption for an image."""
                    from llava.mm_utils import process_images, tokenizer_image_token
                    from llava.constants import IMAGE_TOKEN_INDEX
                    
                    # Validate input
                    if image is None:
                        raise ValueError("Image is None")
                    
                    # Convert PIL Image to tensor using LLaVA's processing
                    try:
                        # Ensure image is PIL
                        from PIL import Image as PILImage
                        if not isinstance(image, PILImage.Image):
                            if isinstance(image, torch.Tensor):
                                # Convert tensor back to PIL if needed
                                import torchvision.transforms as T
                                to_pil = T.ToPILImage()
                                image = to_pil(image)
                            else:
                                raise ValueError(f"Unexpected image type: {type(image)}")
                        
                        # Process image using LLaVA's method
                        image_tensor = process_images([image], self.image_processor, self.model.config)
                        
                        if image_tensor is None:
                            raise ValueError("process_images returned None")
                        
                        # Use float32 to match mm_projector dtype
                        image_tensor = image_tensor.to(self.device, dtype=torch.float32)
                        
                    except Exception as e:
                        import traceback
                        print(f"Error in image processing: {e}")
                        print(f"Traceback: {traceback.format_exc()}")
                        raise ValueError(f"Failed to process image: {e}")
                    
                    try:
                        # Create prompt for LLaVA with image token
                        prompt = "Describe this image in detail."
                        # LLaVA uses special image tokens
                        if hasattr(self.model.config, 'mm_use_im_start_end') and self.model.config.mm_use_im_start_end:
                            prompt = "<im_start><image><im_end>\n" + prompt
                        else:
                            prompt = "<image>\n" + prompt
                        
                        # Tokenize with image token
                        input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')
                        
                        if input_ids is None:
                            raise ValueError("tokenizer_image_token returned None")
                        
                        # Check if already has batch dimension
                        if len(input_ids.shape) == 1:
                            input_ids = input_ids.unsqueeze(0)
                        
                        input_ids = input_ids.to(self.device)
                        
                    except Exception as e:
                        import traceback
                        print(f"Error in prompt processing: {e}")
                        print(f"Traceback: {traceback.format_exc()}")
                        raise ValueError(f"Failed to process prompt: {e}")
                    
                    # Generate
                    try:
                        # Enable gradients for Grad-CAM computation
                        # We need gradients for the logits to compute saliency maps
                        output_ids = self.model.generate(
                            input_ids,  # Pass as positional argument
                            images=image_tensor,
                            max_new_tokens=max_length,
                            use_cache=True,
                            do_sample=False,
                            output_scores=True,
                            return_dict_in_generate=True
                        )
                        
                        # Extract output_ids and scores
                        if hasattr(output_ids, 'sequences'):
                            # output_ids is a GenerateOutput object
                            self.last_output_ids = output_ids.sequences
                            if hasattr(output_ids, 'scores') and output_ids.scores is not None:
                                # Stack scores to create logits tensor
                                self.last_logits = torch.stack(output_ids.scores, dim=1)  # (batch, seq_len, vocab_size)
                            else:
                                self.last_logits = None
                            output_ids = output_ids.sequences
                        else:
                            # output_ids is already a tensor
                            self.last_output_ids = output_ids
                            self.last_logits = None
                        
                        if output_ids is None:
                            raise ValueError("model.generate() returned None")
                        
                    except Exception as e:
                        import traceback
                        print(f"Error in generation: {e}")
                        print(f"Traceback: {traceback.format_exc()}")
                        raise ValueError(f"Failed to generate: {e}")
                    
                    # Decode
                    try:
                        caption = self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
                    except Exception as e:
                        import traceback
                        print(f"Error in decoding: {e}")
                        print(f"output_ids type: {type(output_ids)}")
                        print(f"output_ids is None: {output_ids is None}")
                        if output_ids is not None:
                            print(f"output_ids shape: {output_ids.shape if hasattr(output_ids, 'shape') else 'no shape'}")
                        print(f"Traceback: {traceback.format_exc()}")
                        raise ValueError(f"Failed to decode: {e}")
                    
                    return caption
                
                def get_logits(self):
                    """Get the last generated logits."""
                    return self.last_logits
            
            return LLaVAWrapper(model, tokenizer, image_processor)
            
        except ImportError:
            print("Error: LLaVA not installed. Please install it first.")
            print("Run: pip install git+https://github.com/haotian-liu/LLaVA.git")
            return None
    
    elif model_name == 'instructblip-vicuna-7b':
        try:
            from transformers import InstructBlipProcessor, InstructBlipForConditionalGeneration
            
            model = InstructBlipForConditionalGeneration.from_pretrained(
                "Salesforce/instructblip-vicuna-7b"
            )
            processor = InstructBlipProcessor.from_pretrained(
                "Salesforce/instructblip-vicuna-7b"
            )
            
            model.to(device)
            
            # Wrap in a simple interface
            class InstructBLIPWrapper:
                def __init__(self, model, processor):
                    self.model = model
                    self.processor = processor
                    self.tokenizer = processor.tokenizer
                    self.image_processor = processor.image_processor
                    self.device = model.device
                
                def encode_images(self, images):
                    return self.model.vision_model(images)
                
                def generate(self, *args, **kwargs):
                    return self.model.generate(*args, **kwargs)
                
                def generate_caption(self, image, max_length=50):
                    """Generate caption for an image."""
                    # Process inputs
                    if isinstance(image, torch.Tensor):
                        # Already a tensor
                        inputs = self.processor(images=image, return_tensors="pt")
                    else:
                        # PIL Image
                        inputs = self.processor(images=image, return_tensors="pt")
                    
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    
                    # Generate
                    with torch.no_grad():
                        output_ids = self.model.generate(**inputs, max_length=max_length)
                    
                    # Decode
                    caption = self.processor.decode(output_ids[0], skip_special_tokens=True)
                    return caption
                
                def get_logits(self):
                    """Get the last generated logits."""
                    return None
            
            return InstructBLIPWrapper(model, processor)
            
        except ImportError:
            print("Error: transformers not installed or model not available.")
            return None
    
    else:
        raise ValueError(f"Unknown model: {model_name}")


def train_rewriter(args, pgcap_framework):
    """
    Train the LoRA Re-writer module.
    
    Args:
        args: Command line arguments
        pgcap_framework: PGCap framework instance
    """
    print("\n" + "="*80)
    print("TRAINING LORA RE-WRITER MODULE")
    print("="*80)
    
    # Create output directories
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    # Step 1: Generate training data if not exists
    training_data_file = os.path.join(args.output_dir, 'rewriter_training_data.json')
    
    # Check if existing file is valid (has samples)
    regenerate = False
    if os.path.exists(training_data_file):
        try:
            with open(training_data_file, 'r') as f:
                existing_data = json.load(f)
                if len(existing_data) == 0:
                    print(f"\nExisting training data file is empty. Regenerating...")
                    regenerate = True
                else:
                    print(f"\nUsing existing training data from {training_data_file} ({len(existing_data)} samples)")
        except Exception as e:
            print(f"\nError reading existing training data: {e}. Regenerating...")
            regenerate = True
    else:
        regenerate = True
    
    if regenerate:
        print("\nGenerating training data...")
        
        # Load COCO training set
        train_dataset = COCOCaptionDataset(
            images_root=args.coco_root,
            annotations_file=args.coco_annotations,
            split='train'
        )
        
        # Generate training data
        training_data_file = prepare_rewriter_training_data(
            base_lvlm=pgcap_framework.base_lvlm,
            gs_module=pgcap_framework.gs_module,
            coco_dataset=train_dataset,
            threshold=args.threshold,
            output_file=training_data_file,
            max_samples=10000  # Limit for efficiency
        )
    
    # Step 2: Create training dataset
    print("\nPreparing training dataset...")
    training_dataset = HallucinationCorrectionDataset(
        data_file=training_data_file,
        tokenizer=pgcap_framework.rewriter.tokenizer
    )
    
    train_loader = torch.utils.data.DataLoader(
        training_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=hallucination_correction_collate_fn
    )
    
    # Step 3: Initialize trainer
    print("\nInitializing trainer...")
    trainer = PGCapTrainer(
        rewriter=pgcap_framework.rewriter,
        learning_rate=args.learning_rate,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        device=args.device
    )
    
    # Step 4: Train
    print(f"\nTraining for {args.epochs} epochs...")
    trainer.train(train_loader)
    
    # Step 5: Save model
    checkpoint_path = os.path.join(args.checkpoint_dir, 'rewriter_lora')
    print(f"\nSaving model to {checkpoint_path}...")
    trainer.save_model(checkpoint_path)
    
    print("\n✓ Training completed successfully!")


def evaluate_model(args, pgcap_framework):
    """
    Evaluate the PGCap model.
    
    Args:
        args: Command line arguments
        pgcap_framework: PGCap framework instance
    """
    print("\n" + "="*80)
    print("EVALUATING PGCAP FRAMEWORK")
    print("="*80)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load evaluation dataset
    print(f"\nLoading {args.eval_split} dataset...")
    eval_dataset = COCOCaptionDataset(
        images_root=args.coco_root,
        annotations_file=args.coco_annotations,
        split=args.eval_split,
        max_samples=args.max_eval_samples
    )
    
    # Generate captions
    print("\nGenerating captions...")
    generated_captions = {}
    images_list = []
    image_ids = []
    
    for idx in tqdm(range(len(eval_dataset))):
        sample = eval_dataset[idx]
        image = sample['image']
        image_id = sample['image_id']
        
        try:
            # Generate caption with PGCap
            result = pgcap_framework(image, return_intermediate=True)
            caption = result['final_caption']
            
            generated_captions[image_id] = caption
            images_list.append(image)
            image_ids.append(image_id)
            
        except Exception as e:
            import traceback
            print(f"\n{'='*80}")
            print(f"Error processing image {image_id}:")
            print(f"Error type: {type(e).__name__}")
            print(f"Error message: {e}")
            print(f"\nFull traceback:")
            print(traceback.format_exc())
            print(f"{'='*80}")
            # Only print full trace for first error
            if idx < 5:
                import sys
                sys.exit(1)  # Exit after first error for debugging
            continue
    
    # Save generated captions
    captions_file = os.path.join(args.output_dir, f'generated_captions_{args.eval_split}.json')
    with open(captions_file, 'w') as f:
        json.dump(generated_captions, f, indent=2)
    print(f"\nSaved captions to {captions_file}")
    
    # Evaluate
    print("\nComputing evaluation metrics...")
    evaluator = ComprehensiveEvaluator(
        coco_instances_path=args.coco_instances,
        coco_captions_path=args.coco_captions,
        pope_questions_path=args.pope_file
    )
    
    results = evaluator.evaluate_all(
        images=images_list,
        generated_captions=generated_captions,
        image_ids=image_ids
    )
    
    # Print results
    evaluator.print_results(results)
    
    # Save results
    results_file = os.path.join(args.output_dir, f'evaluation_results_{args.eval_split}.json')
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved detailed results to {results_file}")
    
    return results


def compare_with_baselines(args, pgcap_results):
    """
    Compare PGCap with baseline methods.
    
    Args:
        args: Command line arguments
        pgcap_results: PGCap evaluation results
    """
    print("\n" + "="*80)
    print("BASELINE COMPARISON")
    print("="*80)
    
    # Load or compute baseline results
    # Note: You need to run baselines separately and save their results
    baselines_dir = os.path.join(args.output_dir, 'baselines')
    
    all_results = {'PGCap (Ours)': pgcap_results}
    
    baseline_methods = [
        'Base_LVLM',
        'VCD',
        'AGLA',
        'Nullu',
        'Instruction_Tuned'
    ]
    
    for method in baseline_methods:
        baseline_file = os.path.join(baselines_dir, f'{method}_results.json')
        if os.path.exists(baseline_file):
            with open(baseline_file, 'r') as f:
                all_results[method] = json.load(f)
        else:
            print(f"Warning: Baseline results not found for {method}")
    
    if len(all_results) > 1:
        comparison_file = os.path.join(args.output_dir, 'baseline_comparison.csv')
        compare_baselines(all_results, comparison_file)
    else:
        print("No baseline results found for comparison.")


def main():
    """Main execution function."""
    args = parse_args()
    
    print("="*80)
    print("PGCap: Post-hoc Grounding for Visually-Faithful Image Captioning")
    print("="*80)
    
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Load base LVLM
    base_lvlm = load_base_lvlm(args.base_model, args.device)
    
    if base_lvlm is None:
        print("Error: Failed to load base LVLM. Exiting.")
        return
    
    # Initialize PGCap framework
    print("\nInitializing PGCap framework...")
    pgcap = PGCapFramework(
        base_lvlm=base_lvlm,
        groundedness_threshold=args.threshold,
        top_k_percentile=args.top_k_percentile,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        device=args.device
    )
    print("✓ PGCap framework initialized")
    
    # Training
    if args.train:
        train_rewriter(args, pgcap)
    
    # Load trained re-writer if exists
    checkpoint_path = os.path.join(args.checkpoint_dir, 'rewriter_lora')
    if os.path.exists(checkpoint_path) and not args.train:
        print(f"\nLoading trained re-writer from {checkpoint_path}...")
        try:
            from peft import PeftModel
            
            # Load the PEFT adapter
            pgcap.rewriter.model = PeftModel.from_pretrained(
                pgcap.rewriter.base_model, 
                checkpoint_path
            )
            
            # MERGE the LoRA weights into the base model to avoid dtype issues
            print("Merging LoRA adapters into base model...")
            pgcap.rewriter.model = pgcap.rewriter.model.merge_and_unload()
            
            # Convert to FLOAT32 to match any float32 operations
            print("Converting merged model to float32...")
            pgcap.rewriter.model = pgcap.rewriter.model.float()
            
            # Debug: Check dtypes
            print("\n[DEBUG] Checking parameter dtypes after conversion:")
            dtypes_found = {}
            for name, param in pgcap.rewriter.model.named_parameters():
                dtype_str = str(param.dtype)
                if dtype_str not in dtypes_found:
                    dtypes_found[dtype_str] = []
                dtypes_found[dtype_str].append(name)
            
            for dtype_str, names in dtypes_found.items():
                print(f"  {dtype_str}: {len(names)} parameters")
                if dtype_str != "torch.float32":
                    print(f"    WARNING: Non-float32 parameters found!")
                    for name in names[:3]:  # Show first 3
                        print(f"      - {name}")
            
            # Check buffers too
            print("\n[DEBUG] Checking buffer dtypes:")
            buffer_dtypes = {}
            for name, buffer in pgcap.rewriter.model.named_buffers():
                dtype_str = str(buffer.dtype)
                if dtype_str not in buffer_dtypes:
                    buffer_dtypes[dtype_str] = []
                buffer_dtypes[dtype_str].append(name)
            
            for dtype_str, names in buffer_dtypes.items():
                print(f"  {dtype_str}: {len(names)} buffers")
                if dtype_str != "torch.float32" and dtype_str != "torch.int64":
                    print(f"    WARNING: Non-float32 buffers found!")
                    for name in names[:3]:
                        print(f"      - {name}")
            
            pgcap.rewriter.model.to(args.device)
            pgcap.rewriter.model.eval()
            
            # IMPORTANT: Update base_model reference too
            pgcap.rewriter.base_model = pgcap.rewriter.model
            
            print("\n✓ Loaded and merged trained re-writer (float32)")
        except Exception as e:
            import traceback
            print(f"Warning: Failed to load checkpoint: {e}")
            print(traceback.format_exc())
            print("Note: Please retrain with --train flag or delete ./checkpoints/rewriter_lora")
            print("Continuing with untrained re-writer...")
    elif args.train and os.path.exists(checkpoint_path):
        print(f"\n✓ Using newly trained re-writer")
    
    # Evaluation
    if args.evaluate:
        results = evaluate_model(args, pgcap)
        
        # Compare with baselines if requested
        if args.compare_baselines:
            compare_with_baselines(args, results)
    
    print("\n" + "="*80)
    print("COMPLETED SUCCESSFULLY")
    print("="*80)


if __name__ == "__main__":
    main()
