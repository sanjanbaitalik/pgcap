"""
Evaluation metrics for PGCap framework.
Implements CHAIR, POPE, CIDEr, SPICE, and TIGEr metrics.
"""

import torch
import numpy as np
from collections import defaultdict
from typing import List, Dict, Tuple
import json
from pycocotools.coco import COCO
from pycocoevalcap.eval import COCOEvalCap
import re


class CHAIRMetric:
    """
    CHAIR (Caption Hallucination Assessment with Image Relevance).
    Computes CHAIRs (sentence-level) and CHAIRi (instance-level) metrics.
    """
    
    def __init__(self, coco_instances_path: str):
        """
        Args:
            coco_instances_path: Path to COCO instances annotations
        """
        self.coco = COCO(coco_instances_path)
        self.category_dict = {cat['name'].lower(): cat['id'] 
                            for cat in self.coco.loadCats(self.coco.getCatIds())}
    
    def get_objects_in_image(self, image_id: int) -> set:
        """Get set of object categories present in image."""
        ann_ids = self.coco.getAnnIds(imgIds=image_id)
        anns = self.coco.loadAnns(ann_ids)
        
        objects = set()
        for ann in anns:
            cat_id = ann['category_id']
            cat_name = self.coco.loadCats(cat_id)[0]['name'].lower()
            objects.add(cat_name)
        
        return objects
    
    def extract_objects_from_caption(self, caption: str) -> List[str]:
        """Extract object mentions from caption using simple NLP."""
        # Simple word-based extraction
        # In practice, use spaCy or similar for better noun extraction
        words = caption.lower().split()
        objects = []
        
        for word in words:
            # Remove punctuation
            word = re.sub(r'[^\w\s]', '', word)
            if word in self.category_dict:
                objects.append(word)
        
        return objects
    
    def compute_chair(
        self, 
        generated_captions: Dict[int, str],
        image_ids: List[int]
    ) -> Dict[str, float]:
        """
        Compute CHAIR metrics.
        
        Args:
            generated_captions: Dict mapping image_id to generated caption
            image_ids: List of image IDs to evaluate
            
        Returns:
            Dict with CHAIRs and CHAIRi scores
        """
        num_sentences_with_hallucination = 0
        num_hallucinated_objects = 0
        num_mentioned_objects = 0
        
        for image_id in image_ids:
            caption = generated_captions.get(image_id, "")
            
            # Get ground truth objects
            gt_objects = self.get_objects_in_image(image_id)
            
            # Extract mentioned objects
            mentioned_objects = self.extract_objects_from_caption(caption)
            
            if len(mentioned_objects) == 0:
                continue
            
            # Count hallucinations
            has_hallucination = False
            for obj in mentioned_objects:
                num_mentioned_objects += 1
                if obj not in gt_objects:
                    num_hallucinated_objects += 1
                    has_hallucination = True
            
            if has_hallucination:
                num_sentences_with_hallucination += 1
        
        # Compute metrics
        chair_s = num_sentences_with_hallucination / len(image_ids) if len(image_ids) > 0 else 0
        chair_i = num_hallucinated_objects / num_mentioned_objects if num_mentioned_objects > 0 else 0
        
        return {
            'CHAIRs': chair_s,
            'CHAIRi': chair_i,
            'hallucinated_objects': num_hallucinated_objects,
            'total_objects': num_mentioned_objects
        }


class POPEMetric:
    """
    POPE (Polling-based Object Probing Evaluation) metric.
    Evaluates object hallucination through yes/no questions.
    """
    
    def __init__(self, pope_questions_path: str):
        """
        Args:
            pope_questions_path: Path to POPE questions JSON file
        """
        with open(pope_questions_path, 'r') as f:
            self.questions = json.load(f)
    
    def evaluate_model_responses(
        self, 
        model_responses: Dict[str, str]
    ) -> Dict[str, float]:
        """
        Evaluate model responses on POPE benchmark.
        
        Args:
            model_responses: Dict mapping question_id to model's yes/no answer
            
        Returns:
            Dict with accuracy, precision, recall, F1
        """
        true_positives = 0
        false_positives = 0
        true_negatives = 0
        false_negatives = 0
        
        for question in self.questions:
            question_id = question['question_id']
            ground_truth = question['answer'].lower()  # 'yes' or 'no'
            prediction = model_responses.get(question_id, 'no').lower()
            
            if ground_truth == 'yes':
                if prediction == 'yes':
                    true_positives += 1
                else:
                    false_negatives += 1
            else:  # ground_truth == 'no'
                if prediction == 'no':
                    true_negatives += 1
                else:
                    false_positives += 1
        
        # Compute metrics
        accuracy = (true_positives + true_negatives) / len(self.questions)
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'true_positives': true_positives,
            'false_positives': false_positives,
            'true_negatives': true_negatives,
            'false_negatives': false_negatives
        }


class COCOCaptionMetrics:
    """
    Wrapper for COCO caption evaluation metrics (CIDEr, SPICE, etc.).
    """
    
    def __init__(self, coco_annotations_path: str):
        """
        Args:
            coco_annotations_path: Path to COCO captions annotations
        """
        self.coco = COCO(coco_annotations_path)
    
    def evaluate(
        self, 
        generated_captions: List[Dict],
        metrics: List[str] = ['CIDEr', 'SPICE', 'BLEU', 'METEOR', 'ROUGE_L']
    ) -> Dict[str, float]:
        """
        Evaluate generated captions using COCO metrics.
        
        Args:
            generated_captions: List of dicts with 'image_id' and 'caption'
            metrics: List of metric names to compute
            
        Returns:
            Dict with metric scores
        """
        # Create results in COCO format
        results = []
        for item in generated_captions:
            results.append({
                'image_id': item['image_id'],
                'caption': item['caption']
            })
        
        # Save to temporary file
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:
            json.dump(results, f)
            results_file = f.name
        
        # Load results
        coco_result = self.coco.loadRes(results_file)
        
        # Create evaluator
        coco_eval = COCOEvalCap(self.coco, coco_result)
        
        # Evaluate
        coco_eval.evaluate()
        
        # Extract scores
        scores = {}
        for metric in metrics:
            if metric in coco_eval.eval:
                scores[metric] = coco_eval.eval[metric]
        
        # Clean up
        import os
        os.remove(results_file)
        
        return scores


class TIGErMetric:
    """
    TIGEr (Text-to-Image Grounding Evaluation) metric.
    Measures visual grounding quality using a pre-trained grounding model.
    """
    
    def __init__(self, grounding_model_name: str = "google/owlvit-base-patch32"):
        """
        Args:
            grounding_model_name: Name of the text-to-image grounding model
        """
        from transformers import OwlViTProcessor, OwlViTForObjectDetection
        
        self.processor = OwlViTProcessor.from_pretrained(grounding_model_name)
        self.model = OwlViTForObjectDetection.from_pretrained(grounding_model_name)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()
    
    def compute_grounding_score(
        self, 
        image,
        caption: str,
        reference_captions: List[str] = None
    ) -> float:
        """
        Compute TIGEr score for a caption.
        
        Args:
            image: PIL Image
            caption: Generated caption
            reference_captions: Human reference captions (optional)
            
        Returns:
            TIGEr score (0 to 1)
        """
        # Extract noun phrases from caption
        import spacy
        nlp = spacy.load("en_core_web_sm")
        doc = nlp(caption)
        noun_phrases = [chunk.text.lower() for chunk in doc.noun_chunks]
        
        if len(noun_phrases) == 0:
            return 0.0
        
        # Prepare inputs
        # Processor expects a list of strings, not nested list
        inputs = self.processor(
            text=noun_phrases,
            images=image,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.device)
        
        # Get predictions
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Process outputs
        target_sizes = torch.Tensor([image.size[::-1]]).to(self.device)
        results = self.processor.post_process_object_detection(
            outputs=outputs,
            target_sizes=target_sizes,
            threshold=0.1
        )
        
        # Compute grounding score
        boxes = results[0]["boxes"]
        scores = results[0]["scores"]
        
        if len(boxes) == 0:
            return 0.0
        
        # Average detection confidence as grounding score
        tiger_score = scores.mean().item()
        
        return tiger_score
    
    def evaluate_dataset(
        self,
        images: List,
        generated_captions: List[str],
        reference_captions: List[List[str]] = None
    ) -> Dict[str, float]:
        """
        Evaluate TIGEr metric on a dataset.
        
        Args:
            images: List of PIL Images
            generated_captions: List of generated captions
            reference_captions: List of reference caption lists
            
        Returns:
            Dict with mean TIGEr score
        """
        scores = []
        
        for i, (image, caption) in enumerate(zip(images, generated_captions)):
            refs = reference_captions[i] if reference_captions else None
            score = self.compute_grounding_score(image, caption, refs)
            scores.append(score)
        
        return {
            'TIGEr_mean': np.mean(scores),
            'TIGEr_std': np.std(scores)
        }


class ComprehensiveEvaluator:
    """
    Comprehensive evaluator combining all metrics.
    """
    
    def __init__(
        self,
        coco_instances_path: str,
        coco_captions_path: str,
        pope_questions_path: str = None
    ):
        """
        Args:
            coco_instances_path: Path to COCO instances annotations
            coco_captions_path: Path to COCO captions annotations
            pope_questions_path: Path to POPE questions (optional)
        """
        self.chair_metric = CHAIRMetric(coco_instances_path)
        self.coco_metrics = COCOCaptionMetrics(coco_captions_path)
        self.tiger_metric = TIGErMetric()
        
        self.pope_metric = None
        if pope_questions_path:
            self.pope_metric = POPEMetric(pope_questions_path)
    
    def evaluate_all(
        self,
        images: List,
        generated_captions: Dict[int, str],
        image_ids: List[int],
        pope_responses: Dict[str, str] = None
    ) -> Dict[str, float]:
        """
        Run comprehensive evaluation.
        
        Args:
            images: List of PIL Images
            generated_captions: Dict mapping image_id to caption
            image_ids: List of image IDs
            pope_responses: POPE responses (optional)
            
        Returns:
            Dict with all metric scores
        """
        results = {}
        
        print("Computing CHAIR metrics...")
        chair_scores = self.chair_metric.compute_chair(generated_captions, image_ids)
        results.update(chair_scores)
        
        print("Computing COCO metrics (CIDEr, SPICE)...")
        caption_list = [
            {'image_id': img_id, 'caption': generated_captions[img_id]}
            for img_id in image_ids
        ]
        coco_scores = self.coco_metrics.evaluate(caption_list, metrics=['CIDEr', 'SPICE'])
        results.update(coco_scores)
        
        print("Computing TIGEr metric...")
        captions_list = [generated_captions[img_id] for img_id in image_ids]
        tiger_scores = self.tiger_metric.evaluate_dataset(images, captions_list)
        results.update(tiger_scores)
        
        if self.pope_metric and pope_responses:
            print("Computing POPE metrics...")
            pope_scores = self.pope_metric.evaluate_model_responses(pope_responses)
            results.update(pope_scores)
        
        return results
    
    def print_results(self, results: Dict[str, float]):
        """Print evaluation results in a formatted table."""
        print("\n" + "="*60)
        print("EVALUATION RESULTS")
        print("="*60)
        
        print("\nCaption Quality Metrics:")
        print(f"  CIDEr:  {results.get('CIDEr', 0):.4f}")
        print(f"  SPICE:  {results.get('SPICE', 0):.4f}")
        
        print("\nHallucination Metrics:")
        print(f"  CHAIRs: {results.get('CHAIRs', 0):.4f} (lower is better)")
        print(f"  CHAIRi: {results.get('CHAIRi', 0):.4f} (lower is better)")
        
        if 'accuracy' in results:
            print("\nPOPE Metrics:")
            print(f"  Accuracy:  {results.get('accuracy', 0):.4f}")
            print(f"  Precision: {results.get('precision', 0):.4f}")
            print(f"  Recall:    {results.get('recall', 0):.4f}")
            print(f"  F1-Score:  {results.get('f1', 0):.4f}")
        
        print("\nGrounding Metric:")
        print(f"  TIGEr: {results.get('TIGEr_mean', 0):.4f}")
        
        print("="*60 + "\n")


def compare_baselines(
    results_dict: Dict[str, Dict[str, float]],
    output_file: str = None
):
    """
    Compare PGCap with baseline methods.
    
    Args:
        results_dict: Dict mapping method name to results dict
        output_file: Optional file to save comparison table
    """
    import pandas as pd
    
    # Create comparison table
    methods = list(results_dict.keys())
    metrics = ['CIDEr', 'SPICE', 'CHAIRs', 'CHAIRi', 'f1', 'TIGEr_mean']
    
    data = []
    for method in methods:
        row = [method]
        for metric in metrics:
            value = results_dict[method].get(metric, 0)
            row.append(value)
        data.append(row)
    
    df = pd.DataFrame(data, columns=['Method'] + metrics)
    
    print("\n" + "="*80)
    print("BASELINE COMPARISON")
    print("="*80)
    print(df.to_string(index=False))
    print("="*80 + "\n")
    
    if output_file:
        df.to_csv(output_file, index=False)
        print(f"Comparison saved to {output_file}")


if __name__ == "__main__":
    # Example usage
    print("Evaluation metrics module loaded successfully!")
    
    # Example: Evaluate on COCO
    # evaluator = ComprehensiveEvaluator(
    #     coco_instances_path="path/to/instances_val2014.json",
    #     coco_captions_path="path/to/captions_val2014.json"
    # )
    # 
    # results = evaluator.evaluate_all(images, generated_captions, image_ids)
    # evaluator.print_results(results)
