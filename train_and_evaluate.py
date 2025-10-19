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
    HallucinationCorrectionDataset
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
    
    if model_name == 'llava-1.5-7b':
        try:
            from llava.model.builder import load_pretrained_model
            from llava.mm_utils import get_model_name_from_path
            
            model_path = "liuhaotian/llava-v1.5-7b"
            tokenizer, model, image_processor, context_len = load_pretrained_model(
                model_path=model_path,
                model_base=None,
                model_name=get_model_name_from_path(model_path),
                device=device
            )
            
            # Wrap in a simple interface
            class LLaVAWrapper:
                def __init__(self, model, tokenizer, image_processor):
                    self.model = model
                    self.tokenizer = tokenizer
                    self.image_processor = image_processor
                    
                def encode_images(self, images):
                    return self.model.encode_images(images)
                
                def generate(self, *args, **kwargs):
                    return self.model.generate(*args, **kwargs)
            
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
                
                def encode_images(self, images):
                    return self.model.vision_model(images)
                
                def generate(self, *args, **kwargs):
                    return self.model.generate(*args, **kwargs)
            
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
    
    if not os.path.exists(training_data_file):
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
    else:
        print(f"\nUsing existing training data from {training_data_file}")
    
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
        num_workers=4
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
            print(f"\nError processing image {image_id}: {e}")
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
    if os.path.exists(checkpoint_path):
        print(f"\nLoading trained re-writer from {checkpoint_path}...")
        pgcap.rewriter.model = pgcap.rewriter.model.from_pretrained(checkpoint_path)
        print("✓ Loaded trained re-writer")
    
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
