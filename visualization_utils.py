"""
Visualization utilities for qualitative analysis of PGCap.
Creates visual examples showing hallucination detection and correction.
"""
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from typing import List, Dict, Tuple
import torch
import cv2


def visualize_comparison(
    image: Image.Image,
    methods_captions: Dict[str, str],
    ground_truth: List[str],
    save_path: str = None,
    title: str = "Caption Comparison"
):
    """
    Create a visual comparison of captions from different methods.
    
    Args:
        image: Input image
        methods_captions: Dict of {method_name: caption}
        ground_truth: List of ground truth captions
        save_path: Path to save figure
        title: Figure title
    """
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 1, height_ratios=[2, 1], hspace=0.3)
    
    # Top: Image
    ax_img = fig.add_subplot(gs[0])
    ax_img.imshow(image)
    ax_img.axis('off')
    ax_img.set_title(title, fontsize=16, fontweight='bold', pad=20)
    
    # Bottom: Captions
    ax_text = fig.add_subplot(gs[1])
    ax_text.axis('off')
    
    # Prepare caption text
    caption_text = "Ground Truth:\n"
    for i, gt in enumerate(ground_truth[:2], 1):
        caption_text += f"  {i}. {gt}\n"
    caption_text += "\n"
    
    # Color code for different methods
    colors = {
        'PGCap (Ours)': 'green',
        'Base LVLM': 'gray',
        'VCD': 'blue',
        'AGLA': 'orange',
        'Nullu': 'purple'
    }
    
    y_pos = 0.9
    for method, caption in methods_captions.items():
        color = colors.get(method, 'black')
        ax_text.text(0, y_pos, f"{method}:", fontweight='bold', 
                    fontsize=11, color=color, transform=ax_text.transAxes)
        ax_text.text(0.02, y_pos - 0.08, f"{caption}", fontsize=10, 
                    transform=ax_text.transAxes, wrap=True)
        y_pos -= 0.20
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def visualize_gradcam_heatmap(
    image: Image.Image,
    saliency_map: np.ndarray,
    caption: str,
    highlighted_tokens: List[int] = None,
    save_path: str = None,
    title: str = "Grad-CAM Visualization"
):
    """
    Visualize Grad-CAM saliency heatmap overlaid on image.
    
    Args:
        image: Original image
        saliency_map: 2D saliency map from Grad-CAM
        caption: Generated caption
        highlighted_tokens: Indices of tokens to highlight (hallucinations)
        save_path: Path to save figure
        title: Figure title
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Original image
    axes[0].imshow(image)
    axes[0].set_title('Original Image', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    # Saliency heatmap
    # Resize saliency map to match image size
    img_array = np.array(image)
    saliency_resized = cv2.resize(saliency_map, (img_array.shape[1], img_array.shape[0]))
    
    axes[1].imshow(saliency_resized, cmap='jet', alpha=0.8)
    axes[1].set_title('Grad-CAM Heatmap', fontsize=12, fontweight='bold')
    axes[1].axis('off')
    
    # Overlay
    axes[2].imshow(img_array)
    axes[2].imshow(saliency_resized, cmap='jet', alpha=0.4)
    axes[2].set_title('Overlay', fontsize=12, fontweight='bold')
    axes[2].axis('off')
    
    # Add caption with highlighted tokens
    caption_text = "Caption: "
    if highlighted_tokens:
        tokens = caption.split()
        for i, token in enumerate(tokens):
            if i in highlighted_tokens:
                caption_text += f"\\033[91m{token}\\033[0m "  # Red for hallucinations
            else:
                caption_text += f"{token} "
    else:
        caption_text += caption
    
    fig.suptitle(title + "\n" + caption_text, fontsize=14, y=0.05)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def visualize_correction_process(
    image: Image.Image,
    initial_caption: str,
    hallucination_mask: List[int],
    final_caption: str,
    groundedness_scores: List[float] = None,
    save_path: str = None
):
    """
    Visualize the complete PGCap correction process.
    
    Args:
        image: Input image
        initial_caption: Caption before correction
        hallucination_mask: Binary mask (1=hallucination, 0=grounded)
        final_caption: Caption after correction
        groundedness_scores: GS scores for each token
        save_path: Path to save figure
    """
    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(3, 2, height_ratios=[2, 1, 1], hspace=0.3, wspace=0.3)
    
    # Top: Original image (span both columns)
    ax_img = fig.add_subplot(gs[0, :])
    ax_img.imshow(image)
    ax_img.axis('off')
    ax_img.set_title('Input Image', fontsize=14, fontweight='bold')
    
    # Middle left: Initial caption with highlighting
    ax_initial = fig.add_subplot(gs[1, 0])
    ax_initial.axis('off')
    ax_initial.set_title('Step 1: Initial Caption + Hallucination Detection', 
                        fontsize=12, fontweight='bold')
    
    tokens = initial_caption.split()
    caption_colored = ""
    for i, token in enumerate(tokens):
        if i < len(hallucination_mask) and hallucination_mask[i] == 1:
            caption_colored += f"\\033[91m[{token}]\\033[0m "  # Red brackets for hallucinations
        else:
            caption_colored += f"{token} "
    
    ax_initial.text(0.1, 0.7, caption_colored, fontsize=11, 
                   transform=ax_initial.transAxes, wrap=True)
    ax_initial.text(0.1, 0.3, f"Detected {sum(hallucination_mask)} hallucinations", 
                   fontsize=10, color='red', transform=ax_initial.transAxes)
    
    # Middle right: Groundedness scores
    if groundedness_scores:
        ax_scores = fig.add_subplot(gs[1, 1])
        ax_scores.set_title('Groundedness Scores (GS)', fontsize=12, fontweight='bold')
        
        # Bar plot of GS scores
        colors = ['red' if h == 1 else 'green' for h in hallucination_mask]
        ax_scores.barh(range(len(groundedness_scores)), groundedness_scores, color=colors, alpha=0.7)
        ax_scores.axvline(x=0.35, color='black', linestyle='--', label='Threshold (τ=0.35)')
        ax_scores.set_xlabel('GS Score')
        ax_scores.set_yticks(range(len(groundedness_scores)))
        ax_scores.set_yticklabels(tokens[:len(groundedness_scores)], fontsize=8)
        ax_scores.legend()
        ax_scores.invert_yaxis()
    
    # Bottom: Final corrected caption
    ax_final = fig.add_subplot(gs[2, :])
    ax_final.axis('off')
    ax_final.set_title('Step 2: Corrected Caption (LoRA Re-writer)', 
                      fontsize=12, fontweight='bold', color='green')
    
    ax_final.text(0.1, 0.5, final_caption, fontsize=12, color='green',
                 fontweight='bold', transform=ax_final.transAxes, wrap=True)
    
    # Add legend
    legend_text = "Legend:\n  \\033[91m[Red text]\\033[0m = Hallucination detected\n  Green text = Corrected output"
    ax_final.text(0.1, 0.1, legend_text, fontsize=9, transform=ax_final.transAxes)
    
    plt.suptitle('PGCap: Hallucination Detection and Correction Process', 
                fontsize=16, fontweight='bold', y=0.98)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def create_results_table(
    results_dict: Dict[str, Dict[str, float]],
    save_path: str = None
) -> plt.Figure:
    """
    Create a formatted table of evaluation results.
    
    Args:
        results_dict: Dict of {method_name: {metric: score}}
        save_path: Path to save figure
        
    Returns:
        Matplotlib figure
    """
    import pandas as pd
    
    df = pd.DataFrame(results_dict).T
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, len(df) * 0.5 + 2))
    ax.axis('tight')
    ax.axis('off')
    
    # Create table
    table = ax.table(
        cellText=df.round(4).values,
        rowLabels=df.index,
        colLabels=df.columns,
        cellLoc='center',
        loc='center',
        colWidths=[0.15] * len(df.columns)
    )
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style header
    for i in range(len(df.columns)):
        cell = table[(0, i)]
        cell.set_facecolor('#40466e')
        cell.set_text_props(weight='bold', color='white')
    
    # Style rows
    for i in range(1, len(df) + 1):
        for j in range(len(df.columns)):
            cell = table[(i, j)]
            if i % 2 == 0:
                cell.set_facecolor('#f0f0f0')
    
    # Highlight best results
    for col_idx, col in enumerate(df.columns):
        if 'CHAIR' in col:
            best_idx = df[col].idxmin()  # Lower is better
        else:
            best_idx = df[col].idxmax()  # Higher is better
        
        row_idx = list(df.index).index(best_idx) + 1
        cell = table[(row_idx, col_idx)]
        cell.set_facecolor('#90EE90')
        cell.set_text_props(weight='bold')
    
    plt.title('Evaluation Results Comparison', fontsize=14, fontweight='bold', pad=20)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_metrics_comparison(
    results_dict: Dict[str, Dict[str, float]],
    save_path: str = None
):
    """
    Create bar charts comparing metrics across methods.
    
    Args:
        results_dict: Dict of {method_name: {metric: score}}
        save_path: Path to save figure
    """
    import pandas as pd
    
    df = pd.DataFrame(results_dict).T
    
    # Define metric groups
    metric_groups = {
        'Hallucination': ['CHAIRs', 'CHAIRi'],
        'Caption Quality': ['CIDEr', 'SPICE', 'Bleu_4'],
        'Grounding': ['TIGEr_mean']
    }
    
    # Filter available metrics
    available_groups = {}
    for group, metrics in metric_groups.items():
        available = [m for m in metrics if m in df.columns]
        if available:
            available_groups[group] = available
    
    n_groups = len(available_groups)
    fig, axes = plt.subplots(1, n_groups, figsize=(6 * n_groups, 6))
    if n_groups == 1:
        axes = [axes]
    
    for ax, (group_name, metrics) in zip(axes, available_groups.items()):
        df[metrics].plot(kind='bar', ax=ax, width=0.8)
        ax.set_title(group_name, fontsize=14, fontweight='bold')
        ax.set_ylabel('Score', fontsize=12)
        ax.set_xlabel('Method', fontsize=12)
        ax.legend(title='Metric', fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
        
        # Add value labels on bars
        for container in ax.containers:
            ax.bar_label(container, fmt='%.3f', fontsize=8)
    
    plt.suptitle('Performance Comparison Across Methods', 
                fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def create_dataset_examples_grid(
    examples: List[Dict],
    dataset_name: str,
    save_path: str = None
):
    """
    Create a grid of example images with captions from different datasets.
    
    Args:
        examples: List of dicts with 'image', 'captions', 'ground_truth'
        dataset_name: Name of dataset
        save_path: Path to save figure
    """
    n_examples = len(examples)
    fig, axes = plt.subplots(n_examples, 1, figsize=(16, 5 * n_examples))
    if n_examples == 1:
        axes = [axes]
    
    for idx, (ax, example) in enumerate(zip(axes, examples)):
        # Plot image
        ax.imshow(example['image'])
        ax.axis('off')
        
        # Create caption text
        caption_text = f"{dataset_name} Example {idx + 1}\n\n"
        
        if 'ground_truth' in example:
            caption_text += f"Ground Truth: {example['ground_truth']}\n\n"
        
        if 'question' in example:
            caption_text += f"Question: {example['question']}\n\n"
        
        for method, caption in example['captions'].items():
            caption_text += f"{method}: {caption}\n"
        
        ax.set_title(caption_text, fontsize=10, ha='left', loc='left', pad=20)
    
    plt.suptitle(f'{dataset_name} Dataset Examples', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def visualize_pope_results(
    pope_results: Dict[str, Dict[str, float]],
    save_path: str = None
):
    """
    Visualize POPE (object hallucination) results.
    
    Args:
        pope_results: Dict of {method_name: {metric: score}}
        save_path: Path to save figure
    """
    import pandas as pd
    
    df = pd.DataFrame(pope_results).T
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Accuracy comparison
    if 'Accuracy' in df.columns:
        ax1 = axes[0]
        df['Accuracy'].plot(kind='bar', ax=ax1, color='steelblue', width=0.6)
        ax1.set_title('POPE Accuracy (Object Detection)', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Accuracy', fontsize=12)
        ax1.set_xlabel('Method', fontsize=12)
        ax1.set_ylim([0, 1])
        ax1.grid(axis='y', alpha=0.3)
        ax1.set_xticklabels(ax1.get_xticklabels(), rotation=45, ha='right')
        
        # Add value labels
        for container in ax1.containers:
            ax1.bar_label(container, fmt='%.3f', fontsize=10)
    
    # F1 score if available
    if 'F1' in df.columns:
        ax2 = axes[1]
        metrics = ['Precision', 'Recall', 'F1']
        available_metrics = [m for m in metrics if m in df.columns]
        df[available_metrics].plot(kind='bar', ax=ax2, width=0.8)
        ax2.set_title('POPE Detailed Metrics', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Score', fontsize=12)
        ax2.set_xlabel('Method', fontsize=12)
        ax2.legend(title='Metric')
        ax2.grid(axis='y', alpha=0.3)
        ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45, ha='right')
    
    plt.suptitle('POPE Evaluation Results', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
