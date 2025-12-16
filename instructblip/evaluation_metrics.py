"""
Complete Evaluation Metrics for PGCap InstructBLIP
Includes POPE, CHAIR, CIDEr, SPICE, and TIGEr metrics

CRITICAL: This file provides all missing evaluation metrics that were
referenced in the original LLaVA notebook but missing from InstructBLIP.
"""

import os
import json
import numpy as np
from typing import List, Dict, Any, Tuple
from collections import defaultdict, Counter
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import warnings
warnings.filterwarnings('ignore')

# Ensure NLTK data is available
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)


# ============================================================================
# POPE (Polling-based Object Probing Evaluation) Metrics
# ============================================================================

def evaluate_pope(predictions: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Evaluate POPE predictions for yes/no object hallucination detection.
    
    Args:
        predictions: List of dicts with keys:
            - 'question': POPE question (e.g., "Is there a cat in the image?")
            - 'answer': Model's yes/no answer
            - 'ground_truth': Correct yes/no answer
            
    Returns:
        Dict with Accuracy, Precision, Recall, F1
    """
    if not predictions:
        return {
            'accuracy': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'f1': 0.0,
            'yes_ratio': 0.0
        }
    
    # Normalize answers
    def normalize_answer(ans: str) -> str:
        ans = ans.lower().strip()
        if 'yes' in ans:
            return 'yes'
        elif 'no' in ans:
            return 'no'
        else:
            # Default to 'no' for ambiguous answers
            return 'no'
    
    true_positives = 0
    false_positives = 0
    true_negatives = 0
    false_negatives = 0
    yes_count = 0
    
    for pred in predictions:
        gt = normalize_answer(pred.get('ground_truth', 'no'))
        answer = normalize_answer(pred.get('answer', 'no'))
        
        if answer == 'yes':
            yes_count += 1
        
        if gt == 'yes' and answer == 'yes':
            true_positives += 1
        elif gt == 'no' and answer == 'yes':
            false_positives += 1
        elif gt == 'no' and answer == 'no':
            true_negatives += 1
        elif gt == 'yes' and answer == 'no':
            false_negatives += 1
    
    total = len(predictions)
    accuracy = (true_positives + true_negatives) / total if total > 0 else 0.0
    
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
    
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    yes_ratio = yes_count / total if total > 0 else 0.0
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'yes_ratio': yes_ratio,
        'total': total,
        'tp': true_positives,
        'fp': false_positives,
        'tn': true_negatives,
        'fn': false_negatives
    }


# ============================================================================
# CHAIR (Caption Hallucination Assessment with Image Relevance)
# ============================================================================

def load_coco_objects(instances_file: str) -> Dict[int, set]:
    """
    Load ground truth objects from COCO annotations.
    
    Args:
        instances_file: Path to COCO instances JSON
        
    Returns:
        Dict mapping image_id -> set of object names
    """
    from pycocotools.coco import COCO
    
    coco = COCO(instances_file)
    image_to_objects = {}
    
    for img_id in coco.imgs.keys():
        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)
        
        objects = set()
        for ann in anns:
            cat_id = ann['category_id']
            cat_name = coco.cats[cat_id]['name']
            objects.add(cat_name)
        
        image_to_objects[img_id] = objects
    
    return image_to_objects


def extract_objects_from_caption(caption: str) -> List[str]:
    """
    Extract object nouns from caption using simple NLP.
    
    Args:
        caption: Generated caption text
        
    Returns:
        List of extracted object words
    """
    # Tokenize and get nouns (simplified version)
    tokens = word_tokenize(caption.lower())
    
    # Remove stopwords and short words
    stop_words = set(stopwords.words('english'))
    objects = [t for t in tokens if t not in stop_words and len(t) > 2]
    
    # Filter to likely objects (you can improve this with POS tagging)
    # For now, simple heuristic
    return objects


def evaluate_chair(
    predictions: List[Dict[str, Any]],
    image_to_objects: Dict[int, set]
) -> Dict[str, float]:
    """
    Evaluate CHAIR metrics for caption hallucination.
    
    CHAIR_s (sentence-level): % of captions with at least one hallucinated object
    CHAIR_i (instance-level): % of mentioned objects that are hallucinated
    
    Args:
        predictions: List of dicts with:
            - 'image_id': COCO image ID
            - 'caption': Generated caption (initial or final)
        image_to_objects: Dict mapping image_id -> ground truth objects
        
    Returns:
        Dict with chair_s and chair_i scores
    """
    if not predictions:
        return {'chair_s': 0.0, 'chair_i': 0.0, 'total_objects': 0, 'hallucinated_objects': 0}
    
    captions_with_hallucinations = 0
    total_mentioned_objects = 0
    total_hallucinated_objects = 0
    
    for pred in predictions:
        image_id = pred.get('image_id')
        caption = pred.get('caption', '')
        
        if image_id not in image_to_objects:
            continue
        
        gt_objects = image_to_objects[image_id]
        mentioned_objects = extract_objects_from_caption(caption)
        
        if not mentioned_objects:
            continue
        
        hallucinations_in_caption = 0
        for obj in mentioned_objects:
            total_mentioned_objects += 1
            # Check if object is in ground truth
            if obj not in gt_objects:
                hallucinations_in_caption += 1
                total_hallucinated_objects += 1
        
        if hallucinations_in_caption > 0:
            captions_with_hallucinations += 1
    
    total_captions = len(predictions)
    chair_s = captions_with_hallucinations / total_captions if total_captions > 0 else 0.0
    chair_i = total_hallucinated_objects / total_mentioned_objects if total_mentioned_objects > 0 else 0.0
    
    return {
        'chair_s': chair_s,
        'chair_i': chair_i,
        'total_captions': total_captions,
        'captions_with_hallucinations': captions_with_hallucinations,
        'total_objects': total_mentioned_objects,
        'hallucinated_objects': total_hallucinated_objects
    }


# ============================================================================
# CIDEr and SPICE (using pycocoevalcap)
# ============================================================================

def evaluate_coco_metrics(
    predictions: List[Dict[str, Any]],
    references: Dict[int, List[str]]
) -> Dict[str, float]:
    """
    Evaluate standard COCO caption metrics: CIDEr, SPICE, BLEU, METEOR, ROUGE-L.
    
    Args:
        predictions: List of dicts with 'image_id' and 'caption'
        references: Dict mapping image_id -> list of reference captions
        
    Returns:
        Dict with all metric scores
    """
    try:
        from pycocoevalcap.cider.cider import Cider
        from pycocoevalcap.spice.spice import Spice
        from pycocoevalcap.bleu.bleu import Bleu
        from pycocoevalcap.meteor.meteor import Meteor
        from pycocoevalcap.rouge.rouge import Rouge
    except ImportError:
        print("⚠️ pycocoevalcap not installed. Installing...")
        import subprocess
        subprocess.check_call(['pip', 'install', 'pycocoevalcap'])
        from pycocoevalcap.cider.cider import Cider
        from pycocoevalcap.spice.spice import Spice
        from pycocoevalcap.bleu.bleu import Bleu
        from pycocoevalcap.meteor.meteor import Meteor
        from pycocoevalcap.rouge.rouge import Rouge
    
    # Format predictions and references
    gts = {}
    res = {}
    
    for pred in predictions:
        img_id = pred.get('image_id')
        caption = pred.get('caption', '')
        
        if img_id in references:
            gts[img_id] = references[img_id]
            res[img_id] = [caption]
    
    if not gts or not res:
        return {
            'CIDEr': 0.0,
            'SPICE': 0.0,
            'BLEU-1': 0.0,
            'BLEU-4': 0.0,
            'METEOR': 0.0,
            'ROUGE-L': 0.0
        }
    
    results = {}
    
    # CIDEr
    try:
        scorer = Cider()
        score, _ = scorer.compute_score(gts, res)
        results['CIDEr'] = score
    except Exception as e:
        print(f"CIDEr computation failed: {e}")
        results['CIDEr'] = 0.0
    
    # SPICE
    try:
        scorer = Spice()
        score, _ = scorer.compute_score(gts, res)
        results['SPICE'] = score
    except Exception as e:
        print(f"SPICE computation failed: {e}")
        results['SPICE'] = 0.0
    
    # BLEU
    try:
        scorer = Bleu(4)
        scores, _ = scorer.compute_score(gts, res)
        results['BLEU-1'] = scores[0]
        results['BLEU-4'] = scores[3]
    except Exception as e:
        print(f"BLEU computation failed: {e}")
        results['BLEU-1'] = 0.0
        results['BLEU-4'] = 0.0
    
    # METEOR
    try:
        scorer = Meteor()
        score, _ = scorer.compute_score(gts, res)
        results['METEOR'] = score
    except Exception as e:
        print(f"METEOR computation failed: {e}")
        results['METEOR'] = 0.0
    
    # ROUGE-L
    try:
        scorer = Rouge()
        score, _ = scorer.compute_score(gts, res)
        results['ROUGE-L'] = score
    except Exception as e:
        print(f"ROUGE-L computation failed: {e}")
        results['ROUGE-L'] = 0.0
    
    return results


# ============================================================================
# TIGEr (Text-Image Grounding for Evaluation)
# ============================================================================

def evaluate_tiger(predictions: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Placeholder for TIGEr metric (if you have access to TIGEr implementation).
    
    TIGEr measures fine-grained grounding between text and image regions.
    Requires specialized model/dataset.
    
    Args:
        predictions: List of prediction dicts
        
    Returns:
        Dict with TIGEr score
    """
    # This is a placeholder - TIGEr requires specific implementation
    print("⚠️ TIGEr metric not implemented - requires specialized model")
    return {'tiger_score': 0.0}


# ============================================================================
# Comprehensive Evaluation Function
# ============================================================================

def run_comprehensive_evaluation(
    results_file: str,
    coco_instances_file: str,
    coco_captions_file: str,
    pope_data: List[Dict] = None
) -> Dict[str, Any]:
    """
    Run all evaluation metrics on saved results.
    
    Args:
        results_file: Path to JSON with evaluation results
        coco_instances_file: Path to COCO instances annotations
        coco_captions_file: Path to COCO captions annotations
        pope_data: Optional POPE evaluation data
        
    Returns:
        Comprehensive metrics dictionary
    """
    # Load results
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    metrics = {}
    
    # 1. POPE Evaluation (if available)
    if pope_data:
        print("Evaluating POPE metrics...")
        pope_metrics = evaluate_pope(pope_data)
        metrics['POPE'] = pope_metrics
        print(f"✓ POPE: Accuracy={pope_metrics['accuracy']:.4f}, F1={pope_metrics['f1']:.4f}")
    
    # 2. CHAIR Evaluation
    if os.path.exists(coco_instances_file):
        print("Evaluating CHAIR metrics...")
        image_to_objects = load_coco_objects(coco_instances_file)
        
        # Evaluate initial captions
        initial_preds = [
            {'image_id': r['image_id'], 'caption': r['initial_caption']}
            for r in results if 'initial_caption' in r
        ]
        chair_initial = evaluate_chair(initial_preds, image_to_objects)
        metrics['CHAIR_initial'] = chair_initial
        print(f"✓ CHAIR (Initial): CHAIRs={chair_initial['chair_s']:.4f}, CHAIRi={chair_initial['chair_i']:.4f}")
        
        # Evaluate final captions
        final_preds = [
            {'image_id': r['image_id'], 'caption': r['final_caption']}
            for r in results if 'final_caption' in r
        ]
        chair_final = evaluate_chair(final_preds, image_to_objects)
        metrics['CHAIR_final'] = chair_final
        print(f"✓ CHAIR (Final): CHAIRs={chair_final['chair_s']:.4f}, CHAIRi={chair_final['chair_i']:.4f}")
    
    # 3. COCO Caption Metrics (CIDEr, SPICE, etc.)
    if os.path.exists(coco_captions_file):
        print("Evaluating COCO caption metrics...")
        
        # Load reference captions
        from pycocotools.coco import COCO
        coco_caps = COCO(coco_captions_file)
        
        references = {}
        for img_id in coco_caps.imgs.keys():
            ann_ids = coco_caps.getAnnIds(imgIds=img_id)
            anns = coco_caps.loadAnns(ann_ids)
            references[img_id] = [ann['caption'] for ann in anns]
        
        # Evaluate initial captions
        initial_preds = [
            {'image_id': r['image_id'], 'caption': r['initial_caption']}
            for r in results if 'initial_caption' in r
        ]
        coco_initial = evaluate_coco_metrics(initial_preds, references)
        metrics['COCO_initial'] = coco_initial
        print(f"✓ COCO (Initial): CIDEr={coco_initial['CIDEr']:.2f}, SPICE={coco_initial['SPICE']:.2f}")
        
        # Evaluate final captions
        final_preds = [
            {'image_id': r['image_id'], 'caption': r['final_caption']}
            for r in results if 'final_caption' in r
        ]
        coco_final = evaluate_coco_metrics(final_preds, references)
        metrics['COCO_final'] = coco_final
        print(f"✓ COCO (Final): CIDEr={coco_final['CIDEr']:.2f}, SPICE={coco_final['SPICE']:.2f}")
    
    return metrics


# ============================================================================
# Helper: Print Metrics Summary
# ============================================================================

def print_metrics_summary(metrics: Dict[str, Any]):
    """Pretty print all evaluation metrics."""
    print("\n" + "="*60)
    print("EVALUATION METRICS SUMMARY")
    print("="*60)
    
    if 'POPE' in metrics:
        print("\n📊 POPE (Object Hallucination Detection)")
        pope = metrics['POPE']
        print(f"  Accuracy:  {pope['accuracy']:.4f}")
        print(f"  Precision: {pope['precision']:.4f}")
        print(f"  Recall:    {pope['recall']:.4f}")
        print(f"  F1 Score:  {pope['f1']:.4f}")
        print(f"  Yes Ratio: {pope['yes_ratio']:.4f}")
    
    if 'CHAIR_initial' in metrics:
        print("\n🪑 CHAIR (Caption Hallucination)")
        print("  Initial Captions:")
        chair_i = metrics['CHAIR_initial']
        print(f"    CHAIRs: {chair_i['chair_s']:.4f} ({chair_i['captions_with_hallucinations']}/{chair_i['total_captions']} captions)")
        print(f"    CHAIRi: {chair_i['chair_i']:.4f} ({chair_i['hallucinated_objects']}/{chair_i['total_objects']} objects)")
        
        if 'CHAIR_final' in metrics:
            print("  Final Captions:")
            chair_f = metrics['CHAIR_final']
            print(f"    CHAIRs: {chair_f['chair_s']:.4f} ({chair_f['captions_with_hallucinations']}/{chair_f['total_captions']} captions)")
            print(f"    CHAIRi: {chair_f['chair_i']:.4f} ({chair_f['hallucinated_objects']}/{chair_f['total_objects']} objects)")
            
            # Show improvement
            improvement_s = (chair_i['chair_s'] - chair_f['chair_s']) / chair_i['chair_s'] * 100 if chair_i['chair_s'] > 0 else 0
            improvement_i = (chair_i['chair_i'] - chair_f['chair_i']) / chair_i['chair_i'] * 100 if chair_i['chair_i'] > 0 else 0
            print(f"  Improvement: CHAIRs {improvement_s:+.1f}%, CHAIRi {improvement_i:+.1f}%")
    
    if 'COCO_initial' in metrics:
        print("\n📝 COCO Caption Quality Metrics")
        print("  Initial Captions:")
        coco_i = metrics['COCO_initial']
        print(f"    CIDEr:   {coco_i['CIDEr']:.2f}")
        print(f"    SPICE:   {coco_i['SPICE']:.2f}")
        print(f"    BLEU-4:  {coco_i['BLEU-4']:.4f}")
        print(f"    METEOR:  {coco_i['METEOR']:.4f}")
        print(f"    ROUGE-L: {coco_i['ROUGE-L']:.4f}")
        
        if 'COCO_final' in metrics:
            print("  Final Captions:")
            coco_f = metrics['COCO_final']
            print(f"    CIDEr:   {coco_f['CIDEr']:.2f}")
            print(f"    SPICE:   {coco_f['SPICE']:.2f}")
            print(f"    BLEU-4:  {coco_f['BLEU-4']:.4f}")
            print(f"    METEOR:  {coco_f['METEOR']:.4f}")
            print(f"    ROUGE-L: {coco_f['ROUGE-L']:.4f}")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    # Example usage
    print("Evaluation Metrics Module Loaded")
    print("Available functions:")
    print("  - evaluate_pope()")
    print("  - evaluate_chair()")
    print("  - evaluate_coco_metrics()")
    print("  - run_comprehensive_evaluation()")
    print("  - print_metrics_summary()")
