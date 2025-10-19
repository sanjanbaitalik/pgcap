"""
Utility functions for PGCap framework.
"""

import torch
import numpy as np
import json
import os
from typing import List, Dict, Tuple, Optional
import matplotlib.pyplot as plt
from PIL import Image
import seaborn as sns


def save_checkpoint(model, optimizer, epoch, loss, path):
    """
    Save training checkpoint.
    
    Args:
        model: Model to save
        optimizer: Optimizer state
        epoch: Current epoch
        loss: Current loss
        path: Save path
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss
    }
    torch.save(checkpoint, path)
    print(f"Checkpoint saved to {path}")


def load_checkpoint(model, optimizer, path):
    """
    Load training checkpoint.
    
    Args:
        model: Model to load into
        optimizer: Optimizer to load into
        path: Checkpoint path
        
    Returns:
        Tuple of (model, optimizer, epoch, loss)
    """
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    loss = checkpoint['loss']
    print(f"Checkpoint loaded from {path} (Epoch {epoch}, Loss {loss:.4f})")
    return model, optimizer, epoch, loss


def visualize_saliency_map(image, saliency_map, token, save_path=None):
    """
    Visualize Grad-CAM saliency map overlaid on image.
    
    Args:
        image: PIL Image or numpy array
        saliency_map: 2D saliency map
        token: Token text for title
        save_path: Path to save visualization
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Saliency map
    if isinstance(saliency_map, torch.Tensor):
        saliency_map = saliency_map.cpu().numpy()
    
    # Reshape if needed (assuming square patches)
    if saliency_map.ndim == 1:
        side = int(np.sqrt(len(saliency_map)))
        saliency_map = saliency_map.reshape(side, side)
    
    axes[1].imshow(saliency_map, cmap='jet')
    axes[1].set_title(f'Saliency Map for "{token}"')
    axes[1].axis('off')
    
    # Overlay
    if isinstance(image, Image.Image):
        image_np = np.array(image.resize((saliency_map.shape[1], saliency_map.shape[0])))
    else:
        image_np = image
    
    axes[2].imshow(image_np)
    axes[2].imshow(saliency_map, cmap='jet', alpha=0.5)
    axes[2].set_title('Overlay')
    axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_groundedness_scores(captions_data: List[Dict], save_path=None):
    """
    Visualize distribution of groundedness scores.
    
    Args:
        captions_data: List of dicts with 'tokens', 'scores', 'hallucinated'
        save_path: Path to save plot
    """
    grounded_scores = []
    hallucinated_scores = []
    
    for data in captions_data:
        for token, score, is_hal in zip(data['tokens'], data['scores'], data['hallucinated']):
            if is_hal:
                hallucinated_scores.append(score)
            else:
                grounded_scores.append(score)
    
    plt.figure(figsize=(10, 6))
    
    # Plot distributions
    if grounded_scores:
        plt.hist(grounded_scores, bins=50, alpha=0.7, label='Grounded Tokens', color='green')
    if hallucinated_scores:
        plt.hist(hallucinated_scores, bins=50, alpha=0.7, label='Hallucinated Tokens', color='red')
    
    plt.xlabel('Groundedness Score', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Distribution of Groundedness Scores', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Distribution plot saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def compute_statistics(results: List[Dict]) -> Dict:
    """
    Compute statistics from evaluation results.
    
    Args:
        results: List of result dictionaries
        
    Returns:
        Dictionary with statistics
    """
    total_images = len(results)
    total_hallucinations = sum(r.get('num_hallucinations', 0) for r in results)
    images_with_hallucinations = sum(1 for r in results if r.get('num_hallucinations', 0) > 0)
    
    avg_hallucinations = total_hallucinations / total_images if total_images > 0 else 0
    hallucination_rate = images_with_hallucinations / total_images if total_images > 0 else 0
    
    stats = {
        'total_images': total_images,
        'total_hallucinations': total_hallucinations,
        'images_with_hallucinations': images_with_hallucinations,
        'avg_hallucinations_per_image': avg_hallucinations,
        'hallucination_rate': hallucination_rate
    }
    
    return stats


def print_statistics(stats: Dict):
    """Print statistics in a formatted table."""
    print("\n" + "="*60)
    print("STATISTICS")
    print("="*60)
    print(f"Total Images:                    {stats['total_images']}")
    print(f"Total Hallucinations Detected:   {stats['total_hallucinations']}")
    print(f"Images with Hallucinations:      {stats['images_with_hallucinations']}")
    print(f"Average Hallucinations/Image:    {stats['avg_hallucinations_per_image']:.2f}")
    print(f"Hallucination Rate:              {stats['hallucination_rate']*100:.2f}%")
    print("="*60 + "\n")


def create_comparison_table(methods_results: Dict[str, Dict], save_path=None):
    """
    Create a comparison table across methods.
    
    Args:
        methods_results: Dict mapping method name to results dict
        save_path: Path to save table
    """
    import pandas as pd
    
    # Metrics to compare
    metrics = [
        'CIDEr', 'SPICE', 'BLEU_4',
        'CHAIRs', 'CHAIRi',
        'accuracy', 'precision', 'recall', 'f1',
        'TIGEr_mean'
    ]
    
    data = []
    for method, results in methods_results.items():
        row = {'Method': method}
        for metric in metrics:
            value = results.get(metric, '-')
            if isinstance(value, float):
                row[metric] = f"{value:.4f}"
            else:
                row[metric] = value
        data.append(row)
    
    df = pd.DataFrame(data)
    
    print("\n" + "="*100)
    print("METHOD COMPARISON")
    print("="*100)
    print(df.to_string(index=False))
    print("="*100 + "\n")
    
    if save_path:
        df.to_csv(save_path, index=False)
        print(f"Comparison table saved to {save_path}")


def plot_training_curves(train_losses: List[float], val_losses: List[float] = None, save_path=None):
    """
    Plot training and validation loss curves.
    
    Args:
        train_losses: List of training losses
        val_losses: List of validation losses (optional)
        save_path: Path to save plot
    """
    plt.figure(figsize=(10, 6))
    
    epochs = range(1, len(train_losses) + 1)
    plt.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    
    if val_losses:
        plt.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
    
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training Progress', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training curve saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def create_results_summary(results: Dict, output_dir: str):
    """
    Create a comprehensive results summary with visualizations.
    
    Args:
        results: Results dictionary
        output_dir: Directory to save outputs
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Save JSON results
    json_path = os.path.join(output_dir, 'results_summary.json')
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {json_path}")
    
    # Create visualizations
    # 1. Metrics bar chart
    metrics_to_plot = ['CIDEr', 'SPICE', 'CHAIRs', 'CHAIRi', 'f1']
    values = [results.get(m, 0) for m in metrics_to_plot]
    
    plt.figure(figsize=(10, 6))
    colors = ['green', 'green', 'red', 'red', 'blue']
    plt.bar(metrics_to_plot, values, color=colors, alpha=0.7)
    plt.ylabel('Score', fontsize=12)
    plt.title('Evaluation Metrics', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45)
    plt.grid(axis='y', alpha=0.3)
    
    bar_chart_path = os.path.join(output_dir, 'metrics_bar_chart.png')
    plt.savefig(bar_chart_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Bar chart saved to {bar_chart_path}")
    
    # 2. Create markdown report
    markdown_path = os.path.join(output_dir, 'results_report.md')
    with open(markdown_path, 'w') as f:
        f.write("# PGCap Evaluation Results\n\n")
        f.write("## Caption Quality Metrics\n\n")
        f.write(f"- **CIDEr**: {results.get('CIDEr', 0):.4f}\n")
        f.write(f"- **SPICE**: {results.get('SPICE', 0):.4f}\n\n")
        
        f.write("## Hallucination Metrics\n\n")
        f.write(f"- **CHAIRs**: {results.get('CHAIRs', 0):.4f} (lower is better)\n")
        f.write(f"- **CHAIRi**: {results.get('CHAIRi', 0):.4f} (lower is better)\n\n")
        
        if 'f1' in results:
            f.write("## POPE Metrics\n\n")
            f.write(f"- **Accuracy**: {results.get('accuracy', 0):.4f}\n")
            f.write(f"- **Precision**: {results.get('precision', 0):.4f}\n")
            f.write(f"- **Recall**: {results.get('recall', 0):.4f}\n")
            f.write(f"- **F1-Score**: {results.get('f1', 0):.4f}\n\n")
        
        f.write("## Grounding Metric\n\n")
        f.write(f"- **TIGEr**: {results.get('TIGEr_mean', 0):.4f}\n\n")
        
        f.write("## Visualizations\n\n")
        f.write(f"![Metrics Bar Chart](metrics_bar_chart.png)\n")
    
    print(f"Markdown report saved to {markdown_path}")


def validate_config(config: Dict) -> bool:
    """
    Validate configuration dictionary.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        True if valid, False otherwise
    """
    required_keys = [
        'model.base_lvlm',
        'groundedness.threshold',
        'lora.rank',
        'training.num_epochs'
    ]
    
    def get_nested(d, keys):
        """Get nested dictionary value."""
        for key in keys.split('.'):
            d = d.get(key, {})
        return d
    
    for key in required_keys:
        value = get_nested(config, key)
        if not value and value != 0:
            print(f"Error: Missing required config key: {key}")
            return False
    
    return True


def load_config(config_path: str) -> Dict:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to config file
        
    Returns:
        Configuration dictionary
    """
    import yaml
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    if not validate_config(config):
        raise ValueError("Invalid configuration")
    
    return config


if __name__ == "__main__":
    print("Utilities module loaded successfully!")
