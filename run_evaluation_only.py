"""
Run evaluation metrics only (after captions have been generated).
"""
import json
import argparse
from evaluation_metrics import ComprehensiveEvaluator
from PIL import Image
from tqdm import tqdm

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--captions_file', type=str, 
                       default='./outputs/generated_captions_test.json',
                       help='Path to generated captions JSON')
    parser.add_argument('--coco_instances', type=str,
                       default='./data/coco/annotations/instances_val2014.json',
                       help='Path to COCO instances annotations')
    parser.add_argument('--coco_captions', type=str,
                       default='./data/coco/annotations/captions_val2014.json',
                       help='Path to COCO captions annotations')
    parser.add_argument('--coco_images', type=str,
                       default='./data/coco/val2014',
                       help='Path to COCO images directory')
    parser.add_argument('--pope_file', type=str, default=None,
                       help='Path to POPE questions file (optional)')
    parser.add_argument('--output_file', type=str,
                       default='./outputs/evaluation_results.json',
                       help='Path to save evaluation results')
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("RUNNING EVALUATION METRICS ONLY")
    print("=" * 80)
    
    # Load generated captions
    print(f"\nLoading generated captions from {args.captions_file}...")
    with open(args.captions_file, 'r') as f:
        generated_captions = json.load(f)
    
    # Extract image IDs and construct image paths
    # generated_captions is a dict: {image_id: caption}
    # Need to convert string keys to int
    generated_captions = {int(k): v for k, v in generated_captions.items()}
    image_ids = list(generated_captions.keys())
    image_paths = [f"COCO_val2014_{str(img_id).zfill(12)}.jpg" for img_id in image_ids]
    
    print(f"Loaded {len(generated_captions)} captions")
    
    # Load images
    print(f"\nLoading images from {args.coco_images}...")
    images_list = []
    for img_path in tqdm(image_paths, desc="Loading images"):
        # Try to construct full path
        if not img_path.startswith('/'):
            full_path = f"{args.coco_images}/{img_path}"
        else:
            full_path = img_path
        
        try:
            img = Image.open(full_path).convert('RGB')
            images_list.append(img)
        except Exception as e:
            print(f"Warning: Could not load image {img_path}: {e}")
            # Create a dummy image
            images_list.append(Image.new('RGB', (224, 224)))
    
    print(f"Loaded {len(images_list)} images")
    
    # Initialize evaluator
    print("\nInitializing evaluator...")
    
    # Check if we can compute COCO metrics (requires matching image IDs)
    # For test split, we may not have ground truth captions
    print("\nNote: Using test split - COCO reference metrics (CIDEr, SPICE) will be skipped")
    print("Computing CHAIR and TIGEr metrics instead...")
    
    # Import metrics individually
    from evaluation_metrics import CHAIRMetric, TIGErMetric, POPEMetric
    
    results = {}
    
    # CHAIR metric
    print("\nComputing CHAIR metrics...")
    chair_metric = CHAIRMetric(args.coco_instances)
    chair_scores = chair_metric.compute_chair(generated_captions, image_ids)
    results.update(chair_scores)
    
    # TIGEr metric
    print("Computing TIGEr metric...")
    tiger_metric = TIGErMetric()
    captions_list = [generated_captions[img_id] for img_id in image_ids]
    tiger_scores = tiger_metric.evaluate_dataset(images_list, captions_list)
    results.update(tiger_scores)
    
    # POPE metric (if available)
    if args.pope_file:
        print("Computing POPE metrics...")
        pope_metric = POPEMetric(args.pope_file)
        # Note: POPE requires question-answer pairs, skipping for now
        print("  (POPE requires specific question-answer format - skipping)")
    
    print("\nNote: For CIDEr and SPICE scores, you would need to:")
    print("  1. Use validation split instead of test split, OR")
    print("  2. Have ground truth captions for test images")
    
    # Save results
    print(f"\nSaving results to {args.output_file}...")
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Print results
    print("\n" + "=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)
    for metric, value in results.items():
        print(f"{metric:15s}: {value:.4f}")
    print("=" * 80)
    
    print(f"\n✓ Evaluation complete! Results saved to {args.output_file}")

if __name__ == '__main__':
    main()
