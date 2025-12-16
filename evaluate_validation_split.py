"""
Generate captions and evaluate on COCO validation split (for CIDEr, SPICE metrics).
This is a streamlined version that generates captions for a subset and computes all metrics.
"""
import os
import json
import torch
import argparse
from tqdm import tqdm
from PIL import Image
from evaluation_metrics import ComprehensiveEvaluator

def parse_args():
    parser = argparse.ArgumentParser()
    
    # Dataset
    parser.add_argument('--coco_images', type=str,
                       default='./data/coco/val2014',
                       help='Path to COCO validation images')
    parser.add_argument('--coco_instances', type=str,
                       default='./data/coco/annotations/instances_val2014.json',
                       help='Path to COCO instances annotations')
    parser.add_argument('--coco_captions', type=str,
                       default='./data/coco/annotations/captions_val2014.json',
                       help='Path to COCO captions annotations')
    
    # Model
    parser.add_argument('--checkpoint_path', type=str,
                       default='./checkpoints/rewriter_lora',
                       help='Path to trained re-writer checkpoint')
    
    # Output
    parser.add_argument('--output_dir', type=str, default='./outputs',
                       help='Directory to save outputs')
    parser.add_argument('--num_samples', type=int, default=1000,
                       help='Number of validation samples to evaluate (use smaller number for quick test)')
    
    # PGCap parameters
    parser.add_argument('--threshold', type=float, default=0.35,
                       help='Groundedness threshold')
    parser.add_argument('--max_length', type=int, default=50,
                       help='Maximum caption length')
    parser.add_argument('--use_gradcam', action='store_true', default=True,
                       help='Use proper Grad-CAM during inference (slower but more accurate)')
    parser.add_argument('--no_gradcam', dest='use_gradcam', action='store_false',
                       help='Disable Grad-CAM (faster but uses heuristic fallback)')
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    print("\n" + "=" * 80)
    print("VALIDATION SPLIT EVALUATION (with CIDEr & SPICE)")
    print("=" * 80)
    print(f"\nGrad-CAM Mode: {'ENABLED (accurate)' if args.use_gradcam else 'DISABLED (heuristic fallback)'}")
    
    # Import PGCap here to avoid loading on module import
    from pgcap_framework import PGCapFramework
    from train_and_evaluate import load_base_lvlm
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Load base LVLM
    print("\nLoading base LVLM...")
    base_lvlm = load_base_lvlm('llava-1.5-7b', str(device))
    
    if base_lvlm is None:
        print("Error: Failed to load base LVLM. Exiting.")
        return
    
    # Initialize PGCap
    print("\nInitializing PGCap framework...")
    pgcap = PGCapFramework(
        base_lvlm=base_lvlm,
        groundedness_threshold=args.threshold,
        device=str(device)
    )
    print("✓ PGCap framework initialized")
    
    # Load trained checkpoint
    if os.path.exists(args.checkpoint_path):
        print(f"\nLoading trained re-writer from {args.checkpoint_path}...")
        try:
            from peft import PeftModel
            
            # Load the PEFT adapter and merge it
            pgcap.rewriter.model = PeftModel.from_pretrained(
                pgcap.rewriter.base_model,
                args.checkpoint_path
            )
            
            # Merge LoRA weights into base model
            print("Merging LoRA adapters into base model...")
            pgcap.rewriter.model = pgcap.rewriter.model.merge_and_unload()
            
            # Convert to float32
            print("Converting merged model to float32...")
            pgcap.rewriter.model = pgcap.rewriter.model.float()
            pgcap.rewriter.base_model = pgcap.rewriter.model
            
            print("✓ Loaded and merged trained re-writer")
        except Exception as e:
            print(f"Warning: Could not load checkpoint: {e}")
            print("Using untrained re-writer")
    else:
        print(f"\nWarning: Checkpoint not found at {args.checkpoint_path}")
        print("Using untrained re-writer")
    
    # Load validation dataset
    print(f"\nLoading validation dataset (first {args.num_samples} samples)...")
    
    # Load COCO annotations directly
    from pycocotools.coco import COCO
    coco = COCO(args.coco_captions)
    
    # Get image IDs (limit to num_samples)
    img_ids = list(coco.imgs.keys())[:args.num_samples]
    
    print(f"Loaded {len(img_ids)} image IDs from COCO validation set")
    
    # Generate captions
    print("\nGenerating captions...")
    generated_captions = {}
    image_ids = []
    images_list = []
    
    for img_id in tqdm(img_ids, desc="Generating captions"):
        try:
            # Get image info
            img_info = coco.imgs[img_id]
            image_filename = img_info['file_name']
            image_path = os.path.join(args.coco_images, image_filename)
            
            # Load image
            image = Image.open(image_path).convert('RGB')
            
            # Generate caption with PGCap (using __call__ with Grad-CAM option)
            caption = pgcap(image=image, use_gradcam=args.use_gradcam)
            
            generated_captions[img_id] = caption
            image_ids.append(img_id)
            images_list.append(image)
            
        except Exception as e:
            print(f"\nError processing image {img_id}: {e}")
            continue
    
    print(f"\n✓ Generated {len(generated_captions)} captions")
    
    # Debug: Check image ID format
    if len(image_ids) > 0:
        print(f"  Sample image IDs: {image_ids[:5]}")
        print(f"  Image ID types: {type(image_ids[0])}")
    
    # Save generated captions
    os.makedirs(args.output_dir, exist_ok=True)
    captions_file = os.path.join(args.output_dir, 'generated_captions_val.json')
    with open(captions_file, 'w') as f:
        json.dump(generated_captions, f, indent=2)
    print(f"\nSaved captions to {captions_file}")
    
    # Evaluate with all metrics
    print("\nComputing evaluation metrics...")
    evaluator = ComprehensiveEvaluator(
        coco_instances_path=args.coco_instances,
        coco_captions_path=args.coco_captions,
        pope_questions_path=None  # Skip POPE
    )
    
    # Prepare caption list for COCO evaluation
    caption_list = [
        {'image_id': img_id, 'caption': generated_captions[img_id]}
        for img_id in image_ids
    ]
    
    results = {}
    
    # CHAIR metrics
    print("\n1. Computing CHAIR metrics...")
    chair_scores = evaluator.chair_metric.compute_chair(generated_captions, image_ids)
    results.update(chair_scores)
    
    # COCO metrics (CIDEr, SPICE)
    print("2. Computing COCO metrics (CIDEr, SPICE)...")
    
    # Filter to only include images that have ground truth captions
    coco_gt = evaluator.coco_metrics.coco
    valid_img_ids = set(coco_gt.getImgIds())
    
    # Filter caption list to only include images with ground truth
    filtered_caption_list = [
        item for item in caption_list 
        if item['image_id'] in valid_img_ids
    ]
    
    print(f"  Filtered {len(caption_list)} -> {len(filtered_caption_list)} captions with ground truth")
    
    if len(filtered_caption_list) > 0:
        coco_scores = evaluator.coco_metrics.evaluate(filtered_caption_list, metrics=['CIDEr', 'SPICE'])
        results.update(coco_scores)
    else:
        print("  Warning: No captions with ground truth found, skipping COCO metrics")
        results.update({
            'CIDEr': 0.0,
            'SPICE': 0.0,
            'Bleu_1': 0.0,
            'Bleu_2': 0.0,
            'Bleu_3': 0.0,
            'Bleu_4': 0.0,
            'METEOR': 0.0,
            'ROUGE_L': 0.0
        })
    
    # TIGEr metric
    print("3. Computing TIGEr metric...")
    captions_list = [generated_captions[img_id] for img_id in image_ids]
    tiger_scores = evaluator.tiger_metric.evaluate_dataset(images_list, captions_list)
    results.update(tiger_scores)
    
    # Save results
    results_file = os.path.join(args.output_dir, 'evaluation_results_val.json')
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Print results
    print("\n" + "=" * 80)
    print("VALIDATION SPLIT EVALUATION RESULTS")
    print("=" * 80)
    print(f"\nHallucination Metrics:")
    print(f"  CHAIRs (sentence): {results.get('CHAIRs', 0):.4f}")
    print(f"  CHAIRi (instance): {results.get('CHAIRi', 0):.4f}")
    print(f"\nCaption Quality Metrics:")
    print(f"  CIDEr:            {results.get('CIDEr', 0):.4f}")
    print(f"  SPICE:            {results.get('SPICE', 0):.4f}")
    print(f"  BLEU-1:           {results.get('Bleu_1', 0):.4f}")
    print(f"  BLEU-4:           {results.get('Bleu_4', 0):.4f}")
    print(f"  METEOR:           {results.get('METEOR', 0):.4f}")
    print(f"  ROUGE-L:          {results.get('ROUGE_L', 0):.4f}")
    print(f"\nGrounding Metric:")
    print(f"  TIGEr (mean):     {results.get('TIGEr_mean', 0):.4f}")
    print(f"  TIGEr (std):      {results.get('TIGEr_std', 0):.4f}")
    print("=" * 80)
    
    print(f"\n✓ Results saved to {results_file}")

if __name__ == '__main__':
    main()
