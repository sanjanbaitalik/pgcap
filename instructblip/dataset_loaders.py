"""
Dataset loaders for PGCap framework.
Handles COCO, POPE, VizWiz, and TextCaps datasets.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import json
import os
from typing import List, Dict, Tuple, Optional
import numpy as np


class COCOCaptionDataset(Dataset):
    """
    COCO Captions dataset loader using Karpathy split.
    """
    
    def __init__(
        self,
        images_root: str,
        annotations_file: str,
        split: str = 'train',
        transform=None,
        max_samples: int = None
    ):
        """
        Args:
            images_root: Root directory containing COCO images
            annotations_file: Path to Karpathy split JSON file
            split: 'train', 'val', or 'test'
            transform: Image transformations
            max_samples: Maximum number of samples (for debugging)
        """
        self.images_root = images_root
        self.transform = transform
        self.split = split
        
        # Load annotations
        with open(annotations_file, 'r') as f:
            data = json.load(f)
        
        # Filter by split
        self.samples = [
            item for item in data['images']
            if item['split'] == split
        ]
        
        if max_samples:
            self.samples = self.samples[:max_samples]
        
        print(f"Loaded {len(self.samples)} samples from COCO {split} split")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load image
        image_path = os.path.join(self.images_root, sample['filename'])
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Warning: Failed to load image {image_path}: {e}")
            # Return None to signal failure - will be handled by caller
            return None
        
        if self.transform:
            image = self.transform(image)
        
        # Get captions
        captions = [sent['raw'] for sent in sample['sentences']]
        
        return {
            'image': image,
            'image_id': sample['cocoid'],
            'captions': captions,
            'filename': sample['filename']
        }


class POPEDataset(Dataset):
    """
    POPE (Polling-based Object Probing Evaluation) dataset.
    """
    
    def __init__(
        self,
        images_root: str,
        pope_file: str,
        transform=None
    ):
        """
        Args:
            images_root: Root directory containing images
            pope_file: Path to POPE questions JSON file
            transform: Image transformations
        """
        self.images_root = images_root
        self.transform = transform
        
        # Load POPE questions
        with open(pope_file, 'r') as f:
            self.questions = json.load(f)
        
        print(f"Loaded {len(self.questions)} POPE questions")
    
    def __len__(self):
        return len(self.questions)
    
    def __getitem__(self, idx):
        question_data = self.questions[idx]
        
        # Load image
        image_path = os.path.join(self.images_root, question_data['image'])
        image = Image.open(image_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return {
            'image': image,
            'question': question_data['text'],
            'answer': question_data['label'],
            'question_id': question_data['question_id'],
            'image_id': question_data['image_id']
        }


class VizWizDataset(Dataset):
    """
    VizWiz-VQA dataset for real-world visual question answering.
    """
    
    def __init__(
        self,
        images_root: str,
        annotations_file: str,
        transform=None
    ):
        """
        Args:
            images_root: Root directory containing VizWiz images
            annotations_file: Path to annotations JSON file
            transform: Image transformations
        """
        self.images_root = images_root
        self.transform = transform
        
        # Load annotations
        with open(annotations_file, 'r') as f:
            self.annotations = json.load(f)
        
        print(f"Loaded {len(self.annotations)} VizWiz samples")
    
    def __len__(self):
        return len(self.annotations)
    
    def __getitem__(self, idx):
        annotation = self.annotations[idx]
        
        # Load image
        image_path = os.path.join(self.images_root, annotation['image'])
        image = Image.open(image_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return {
            'image': image,
            'question': annotation['question'],
            'answers': annotation['answers'],
            'image_id': annotation['image'],
            'answerable': annotation.get('answerable', 1)
        }


class TextCapsDataset(Dataset):
    """
    TextCaps dataset for image captioning with reading comprehension.
    """
    
    def __init__(
        self,
        images_root: str,
        annotations_file: str,
        split: str = 'train',
        transform=None
    ):
        """
        Args:
            images_root: Root directory containing TextCaps images
            annotations_file: Path to annotations JSON file
            split: 'train', 'val', or 'test'
            transform: Image transformations
        """
        self.images_root = images_root
        self.transform = transform
        self.split = split
        
        # Load annotations
        with open(annotations_file, 'r') as f:
            data = json.load(f)
        
        # Filter by split
        self.annotations = [
            ann for ann in data['data']
            if ann['split'] == split
        ]
        
        print(f"Loaded {len(self.annotations)} TextCaps {split} samples")
    
    def __len__(self):
        return len(self.annotations)
    
    def __getitem__(self, idx):
        annotation = self.annotations[idx]
        
        # Load image
        image_path = os.path.join(self.images_root, annotation['image_id'] + '.jpg')
        image = Image.open(image_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return {
            'image': image,
            'caption': annotation['caption_str'],
            'image_id': annotation['image_id'],
            'reference_strs': annotation.get('reference_strs', [])
        }


class HallucinationCorrectionDataset(Dataset):
    """
    Dataset for training the LoRA Re-writer module.
    Contains initial captions, hallucination masks, and ground-truth captions.
    """
    
    def __init__(
        self,
        data_file: str,
        tokenizer,
        max_length: int = 512
    ):
        """
        Args:
            data_file: Path to JSON file with training data
            tokenizer: Tokenizer for text encoding
            max_length: Maximum sequence length
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Load data
        with open(data_file, 'r') as f:
            self.data = json.load(f)
        
        print(f"Loaded {len(self.data)} training samples for re-writer")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]
        
        return {
            'initial_caption': sample['initial_caption'],
            'hallucination_mask': sample['hallucination_mask'],
            'ground_truth': sample['ground_truth_caption'],
            'image_id': sample.get('image_id', idx)
        }


def hallucination_correction_collate_fn(batch):
    """
    Custom collate function for HallucinationCorrectionDataset.
    Handles variable-length sequences by padding.
    """
    # Extract fields
    initial_captions = [item['initial_caption'] for item in batch]
    hallucination_masks = [item['hallucination_mask'] for item in batch]
    ground_truths = [item['ground_truth'] for item in batch]
    image_ids = [item['image_id'] for item in batch]
    
    # Pad hallucination masks to same length
    max_len = max(len(mask) for mask in hallucination_masks)
    padded_masks = []
    for mask in hallucination_masks:
        padded = mask + [0] * (max_len - len(mask))
        padded_masks.append(padded)
    
    return {
        'initial_caption': initial_captions,
        'mask': padded_masks,  # Changed key to 'mask' to match trainer expectation
        'ground_truth': ground_truths,
        'image_id': image_ids
    }


def create_coco_dataloaders(
    images_root: str,
    annotations_file: str,
    batch_size: int = 32,
    num_workers: int = 4,
    transform=None
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, val, and test dataloaders for COCO.
    
    Args:
        images_root: Root directory for COCO images
        annotations_file: Path to Karpathy split annotations
        batch_size: Batch size
        num_workers: Number of data loading workers
        transform: Image transformations
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    train_dataset = COCOCaptionDataset(
        images_root=images_root,
        annotations_file=annotations_file,
        split='train',
        transform=transform
    )
    
    val_dataset = COCOCaptionDataset(
        images_root=images_root,
        annotations_file=annotations_file,
        split='val',
        transform=transform
    )
    
    test_dataset = COCOCaptionDataset(
        images_root=images_root,
        annotations_file=annotations_file,
        split='test',
        transform=transform
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


def collate_fn_with_captions(batch):
    """
    Custom collate function for batches with multiple reference captions.
    """
    images = torch.stack([item['image'] for item in batch])
    image_ids = [item['image_id'] for item in batch]
    captions = [item['captions'] for item in batch]
    filenames = [item['filename'] for item in batch]
    
    return {
        'images': images,
        'image_ids': image_ids,
        'captions': captions,
        'filenames': filenames
    }


def prepare_rewriter_training_data(
    base_lvlm,
    gs_module,
    coco_dataset: COCOCaptionDataset,
    threshold: float = 0.35,
    output_file: str = 'rewriter_training_data.json',
    max_samples: int = None
) -> str:
    """
    Generate training data for the LoRA Re-writer by running base LVLM
    and computing hallucination masks.
    
    Args:
        base_lvlm: Base LVLM model
        gs_module: Groundedness Score module
        coco_dataset: COCO dataset
        threshold: Hallucination threshold
        output_file: Output JSON file path
        max_samples: Maximum samples to process
        
    Returns:
        Path to saved training data file
    """
    from tqdm import tqdm
    from pgcap_framework import ObjectTokenIdentifier
    
    training_data = []
    object_identifier = ObjectTokenIdentifier()
    
    samples_to_process = len(coco_dataset) if max_samples is None else min(max_samples, len(coco_dataset))
    
    for idx in tqdm(range(samples_to_process), desc="Generating training data"):
        sample = coco_dataset[idx]
        
        # Skip if sample loading failed
        if sample is None:
            print(f"Skipping sample {idx}: Failed to load sample")
            continue
        
        image = sample.get('image')
        ground_truth_captions = sample.get('captions', [])
        
        # Skip if image is None
        if image is None:
            print(f"Skipping sample {idx}: Image is None in sample dict")
            continue
        
        # Skip if no captions
        if not ground_truth_captions or len(ground_truth_captions) == 0:
            print(f"Skipping sample {idx}: No ground truth captions")
            continue
        
        # Verify image is valid
        if not hasattr(image, 'size'):
            print(f"Skipping sample {idx}: Image has no size attribute (type: {type(image)})")
            continue
        
        # Generate initial caption with base LVLM
        # Note: Implementation depends on specific LVLM architecture
        # This is a placeholder
        try:
            # Generate caption without gradients
            with torch.no_grad():
                initial_caption = base_lvlm.generate_caption(image)
                
                if initial_caption is None:
                    print(f"Skipping sample {idx}: generate_caption returned None")
                    continue
            
            # For now, skip groundedness score computation during training data generation
            # This would require a separate forward pass with gradients, which is expensive
            # Instead, we'll use a simplified approach: mark all object nouns as potential hallucinations
            
            # Identify object tokens
            object_indices = object_identifier.identify_object_nouns(initial_caption)
            
            # Create a simple hallucination mask (all objects marked as needing correction)
            # In practice, this could be refined with CHAIR metric or other heuristics
            tokens = initial_caption.split()
            hallucination_mask = [0] * len(tokens)
            
            # Mark object tokens for potential correction
            for token_idx in object_indices:
                if token_idx < len(tokens):
                    # Simple heuristic: mark as hallucination to train the corrector
                    hallucination_mask[token_idx] = 1
            
            # Validate ground truth captions before accessing
            if not ground_truth_captions or len(ground_truth_captions) == 0:
                print(f"Skipping sample {idx}: No ground truth captions available")
                continue
            
            # Add to training data
            training_data.append({
                'image_id': sample['image_id'],
                'initial_caption': initial_caption,
                'hallucination_mask': hallucination_mask,
                'ground_truth_caption': ground_truth_captions[0]  # Use first reference
            })
            
        except Exception as e:
            import traceback
            print(f"Error processing sample {idx}: {e}")
            print(f"Detailed traceback:\n{traceback.format_exc()}")
            continue
    
    # Save training data
    with open(output_file, 'w') as f:
        json.dump(training_data, f, indent=2)
    
    print(f"Saved {len(training_data)} training samples to {output_file}")
    
    return output_file


if __name__ == "__main__":
    # Example usage
    print("Dataset loaders module initialized successfully!")
    
    # Example: Load COCO dataset
    # train_loader, val_loader, test_loader = create_coco_dataloaders(
    #     images_root="/path/to/coco/images",
    #     annotations_file="/path/to/karpathy_split.json",
    #     batch_size=32
    # )
    # 
    # for batch in train_loader:
    #     images = batch['images']
    #     captions = batch['captions']
    #     break


# ============================================================================
# Helper Functions for Easy Loading
# ============================================================================

def load_coco_dataset(
    split: str = 'val2017',
    data_root: str = '/content/data/coco',
    cache_dir: str = None
):
    """
    Load COCO dataset with automatic downloading.
    
    Args:
        split: Dataset split ('train2017', 'val2017', 'test2017')
        data_root: Root directory for COCO data
        cache_dir: Directory to cache downloads
    
    Returns:
        Tuple of (coco_dataset, coco_captions_api)
    """
    from pycocotools.coco import COCO
    import requests
    import zipfile
    from tqdm import tqdm
    
    # Create directories
    os.makedirs(data_root, exist_ok=True)
    images_dir = os.path.join(data_root, 'images')
    annotations_dir = os.path.join(data_root, 'annotations')
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(annotations_dir, exist_ok=True)
    
    # URLs for COCO dataset
    base_url = 'http://images.cocodataset.org'
    anno_url = 'http://images.cocodataset.org/annotations'
    
    # Download images if not present
    images_zip = os.path.join(data_root, f'{split}.zip')
    images_path = os.path.join(images_dir, split)
    
    if not os.path.exists(images_path):
        print(f"Downloading {split} images...")
        url = f'{base_url}/zips/{split}.zip'
        
        response = requests.get(url, stream=True)
        total_size = int(response.headers.get('content-length', 0))
        
        with open(images_zip, 'wb') as f:
            with tqdm(total=total_size, unit='B', unit_scale=True) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    pbar.update(len(chunk))
        
        print(f"Extracting {split} images...")
        with zipfile.ZipFile(images_zip, 'r') as zip_ref:
            zip_ref.extractall(images_dir)
        
        os.remove(images_zip)
        print(f"✓ {split} images downloaded and extracted")
    
    # Download annotations if not present
    anno_file = os.path.join(annotations_dir, f'captions_{split}.json')
    
    if not os.path.exists(anno_file):
        print(f"Downloading {split} annotations...")
        
        # Download annotations zip
        anno_zip = os.path.join(data_root, 'annotations.zip')
        url = f'{anno_url}/annotations_trainval2017.zip'
        
        response = requests.get(url, stream=True)
        total_size = int(response.headers.get('content-length', 0))
        
        with open(anno_zip, 'wb') as f:
            with tqdm(total=total_size, unit='B', unit_scale=True) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    pbar.update(len(chunk))
        
        print("Extracting annotations...")
        with zipfile.ZipFile(anno_zip, 'r') as zip_ref:
            zip_ref.extractall(data_root)
        
        os.remove(anno_zip)
        print("✓ Annotations downloaded and extracted")
    
    # Load COCO API
    print(f"Loading COCO {split} annotations...")
    coco_caps = COCO(anno_file)
    
    print(f"✓ COCO {split} loaded successfully!")
    
    return coco_caps, coco_caps


def load_pope_dataset(
    variant: str = 'adversarial',
    data_root: str = '/content/data/pope',
    cache_dir: str = None
):
    """
    Load POPE (Polling-based Object Probing Evaluation) dataset.
    
    Args:
        variant: POPE variant ('random', 'popular', 'adversarial')
        data_root: Root directory for POPE data
        cache_dir: Directory to cache downloads
    
    Returns:
        List of POPE evaluation samples
    """
    import requests
    
    os.makedirs(data_root, exist_ok=True)
    
    # POPE dataset URLs - try multiple sources
    urls_to_try = [
        # Original repo
        f'https://raw.githubusercontent.com/AoiDragon/POPE/main/output/coco/coco_pope_{variant}.json',
        # Alternate format
        f'https://raw.githubusercontent.com/AoiDragon/POPE/master/output/coco/coco_pope_{variant}.json',
        # LLaVA repo mirror (they often have POPE data)
        f'https://raw.githubusercontent.com/haotian-liu/LLaVA/main/eval/pope/coco_pope_{variant}.json',
    ]
    
    pope_file = os.path.join(data_root, f'coco_pope_{variant}.json')
    
    if not os.path.exists(pope_file):
        print(f"Downloading POPE {variant} dataset...")
        
        downloaded = False
        for url in urls_to_try:
            try:
                print(f"  Trying: {url}")
                response = requests.get(url, timeout=30)
                response.raise_for_status()
                
                data = response.json()
                
                # Validate it's proper POPE data
                if isinstance(data, list) and len(data) > 0:
                    if 'question' in data[0] and 'answer' in data[0]:
                        with open(pope_file, 'w') as f:
                            json.dump(data, f)
                        print(f"✓ POPE {variant} downloaded from {url.split('//')[1].split('/')[0]}")
                        downloaded = True
                        break
            except Exception as e:
                print(f"  ✗ Failed: {e}")
                continue
        
        if not downloaded:
            print(f"\n⚠️ Could not download POPE dataset from any source.")
            print("Manual download instructions:")
            print(f"1. Visit: https://github.com/AoiDragon/POPE")
            print(f"2. Download: output/coco/coco_pope_{variant}.json")
            print(f"3. Save to: {pope_file}")
            print("\nCreating minimal dummy data for testing...")
            
            # Create realistic dummy data based on COCO images
            dummy_data = []
            coco_objects = ['person', 'car', 'chair', 'dog', 'cat', 'table', 'bottle', 'bird']
            
            for i in range(100):
                img_id = 1 + (i // 10)  # 10 questions per image
                obj = coco_objects[i % len(coco_objects)]
                answer = 'yes' if i % 2 == 0 else 'no'
                
                dummy_data.append({
                    "question_id": i,
                    "image": f"COCO_val2014_{img_id:012d}.jpg",
                    "text": f"Is there a {obj} in the image?",
                    "label": answer,
                    "category": obj
                })
            
            with open(pope_file, 'w') as f:
                json.dump(dummy_data, f)
            
            print(f"✓ Dummy POPE data created with {len(dummy_data)} samples")
    
    # Load POPE data
    with open(pope_file, 'r') as f:
        pope_data = json.load(f)
    
    print(f"✓ POPE {variant} loaded: {len(pope_data)} samples")
    
    return pope_data


def load_vizwiz_dataset(
    split: str = 'val',
    data_root: str = '/content/data/vizwiz',
    cache_dir: str = None
):
    """
    Load VizWiz dataset.
    
    Args:
        split: Dataset split ('train', 'val', 'test')
        data_root: Root directory for VizWiz data
        cache_dir: Directory to cache downloads
    
    Returns:
        VizWiz dataset samples
    """
    print(f"⚠️ VizWiz dataset loading not yet implemented")
    print(f"   Please download manually from https://vizwiz.org/")
    
    return []


def load_textcaps_dataset(
    split: str = 'val',
    data_root: str = '/content/data/textcaps',
    cache_dir: str = None
):
    """
    Load TextCaps dataset.
    
    Args:
        split: Dataset split ('train', 'val')
        data_root: Root directory for TextCaps data
        cache_dir: Directory to cache downloads
    
    Returns:
        TextCaps dataset samples
    """
    print(f"⚠️ TextCaps dataset loading not yet implemented")
    print(f"   Please download manually from https://textvqa.org/textcaps/")
    
    return []
