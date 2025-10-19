# PGCap: Post-hoc Grounding for Visually-Faithful Image Captioning

This repository contains the complete implementation of **PGCap**, a novel framework for reducing hallucinations in image captioning by leveraging attribution-based grounding analysis and lightweight parameter-efficient fine-tuning.

## 📋 Overview

PGCap is a two-phase "generate-then-verify-and-correct" pipeline that:

1. **Phase 1: Attribution-based Grounding Analysis**
   - Uses Grad-CAM to compute token-level saliency maps
   - Introduces the Groundedness Score (GS) metric to detect hallucinations
   - Identifies tokens with weak visual grounding

2. **Phase 2: Hallucination Correction via LoRA Re-writer**
   - Employs a lightweight LoRA-based re-writer module
   - Corrects flagged hallucinations while preserving fluency
   - Requires minimal computational overhead

## 🏗️ Architecture

```
Input Image → Base LVLM → Initial Caption
                ↓
        Groundedness Score Module (Grad-CAM)
                ↓
        Hallucination Mask
                ↓
        LoRA Re-writer Module
                ↓
        Final Corrected Caption
```

## 📦 Installation

### Prerequisites
- Python 3.8+
- CUDA 11.7+ (for GPU support)
- 16GB+ GPU memory recommended

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/pgcap.git
cd pgcap
```

2. **Create a virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Install spaCy model**
```bash
python -m spacy download en_core_web_sm
```

5. **Install base LVLM (choose one)**

For LLaVA:
```bash
pip install git+https://github.com/haotian-liu/LLaVA.git
```

For InstructBLIP:
```bash
# Already included in requirements.txt
```

## 📊 Dataset Preparation

### COCO Captions (Karpathy Split)

1. Download COCO 2014 images:
```bash
wget http://images.cocodataset.org/zips/train2014.zip
wget http://images.cocodataset.org/zips/val2014.zip
unzip train2014.zip
unzip val2014.zip
```

2. Download Karpathy split annotations:
```bash
wget http://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip
unzip caption_datasets.zip
```

3. Download COCO instances and captions annotations:
```bash
wget http://images.cocodataset.org/annotations/annotations_trainval2014.zip
unzip annotations_trainval2014.zip
```

### POPE (Optional)

Download POPE questions from the [official repository](https://github.com/AoiDragon/POPE).

### Directory Structure

```
data/
├── coco/
│   ├── train2014/
│   ├── val2014/
│   ├── annotations/
│   │   ├── instances_train2014.json
│   │   ├── instances_val2014.json
│   │   ├── captions_train2014.json
│   │   └── captions_val2014.json
│   └── karpathy_split.json
└── pope/
    └── pope_questions.json
```

## 🚀 Usage

### Quick Start

```python
from pgcap_framework import PGCapFramework
from PIL import Image

# Load base LVLM (placeholder - replace with actual model loading)
base_lvlm = load_your_lvlm()

# Initialize PGCap
pgcap = PGCapFramework(
    base_lvlm=base_lvlm,
    groundedness_threshold=0.35,
    top_k_percentile=10.0,
    device="cuda"
)

# Generate caption
image = Image.open("example.jpg")
caption = pgcap(image)
print(f"Generated Caption: {caption}")
```

### Training the Re-writer Module

```bash
python train_and_evaluate.py \
    --train \
    --base_model llava-1.5-7b \
    --coco_root ./data/coco/train2014 \
    --coco_annotations ./data/coco/karpathy_split.json \
    --coco_instances ./data/coco/annotations/instances_val2014.json \
    --coco_captions ./data/coco/annotations/captions_val2014.json \
    --epochs 5 \
    --batch_size 16 \
    --learning_rate 2e-5 \
    --output_dir ./outputs \
    --checkpoint_dir ./checkpoints
```

### Evaluation

```bash
python train_and_evaluate.py \
    --evaluate \
    --base_model llava-1.5-7b \
    --coco_root ./data/coco/val2014 \
    --coco_annotations ./data/coco/karpathy_split.json \
    --coco_instances ./data/coco/annotations/instances_val2014.json \
    --coco_captions ./data/coco/annotations/captions_val2014.json \
    --pope_file ./data/pope/pope_questions.json \
    --eval_split test \
    --output_dir ./outputs \
    --checkpoint_dir ./checkpoints
```

### Full Pipeline (Train + Evaluate)

```bash
python train_and_evaluate.py \
    --train \
    --evaluate \
    --base_model llava-1.5-7b \
    --coco_root ./data/coco/ \
    --coco_annotations ./data/coco/karpathy_split.json \
    --coco_instances ./data/coco/annotations/instances_val2014.json \
    --coco_captions ./data/coco/annotations/captions_val2014.json \
    --pope_file ./data/pope/pope_questions.json \
    --epochs 5 \
    --batch_size 16 \
    --output_dir ./outputs \
    --checkpoint_dir ./checkpoints \
    --compare_baselines
```

## 📈 Evaluation Metrics

PGCap is evaluated using:

### Caption Quality
- **CIDEr**: Consensus-based metric with TF-IDF weighting
- **SPICE**: Scene graph-based semantic similarity

### Hallucination Detection
- **CHAIR**: Caption Hallucination Assessment with Image Relevance
  - CHAIRs: Sentence-level hallucination rate
  - CHAIRi: Instance-level hallucination rate
- **POPE**: Polling-based Object Probing Evaluation
  - Accuracy, Precision, Recall, F1-Score

### Visual Grounding
- **TIGEr**: Text-to-Image Grounding Evaluation

## 🔧 Configuration

### Hyperparameters

Key hyperparameters and their default values:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `groundedness_threshold` | 0.35 | Threshold τ for hallucination detection |
| `top_k_percentile` | 10.0 | Top-k% patches for GS calculation |
| `lora_rank` | 8 | Rank r for LoRA decomposition |
| `lora_alpha` | 16 | Scaling factor α for LoRA |
| `learning_rate` | 2e-5 | Learning rate for re-writer training |
| `num_epochs` | 5 | Training epochs |
| `batch_size` | 16 | Training batch size |

### Model Configuration

Adjust in `pgcap_framework.py`:

```python
# Change target layer for Grad-CAM
gs_module = GroundednessScoreModule(
    model=base_lvlm,
    target_layer_name="blocks[-1].norm1",  # Modify for different architectures
    top_k_percentile=10.0,
    device="cuda"
)

# Modify LoRA configuration
rewriter = LoRARewriterModule(
    base_model_name="gpt2",  # Change base model
    lora_rank=8,
    lora_alpha=16,
    num_layers=2
)
```

## 📊 Expected Results

Based on the paper's experimental setup, expected performance on COCO Captions (Karpathy test split):

| Metric | Base LVLM | VCD | AGLA | PGCap (Ours) |
|--------|-----------|-----|------|--------------|
| CIDEr  | ~115      | ~118| ~120 | **~125**     |
| SPICE  | ~21.5     | ~22 | ~22.5| **~23.8**    |
| CHAIRs | ~25%      | ~18%| ~15% | **~8%**      |
| CHAIRi | ~12%      | ~9% | ~7%  | **~3.5%**    |
| POPE F1| ~0.82     | ~0.85|~0.87| **~0.91**    |
| TIGEr  | ~0.65     | ~0.70|~0.73| **~0.79**    |

*Note: Actual results may vary based on implementation details and hardware.*

## 🏛️ Project Structure

```
pgcap/
├── pgcap_framework.py         # Main PGCap framework implementation
├── evaluation_metrics.py      # Evaluation metrics (CHAIR, POPE, etc.)
├── dataset_loaders.py         # Dataset loaders for COCO, POPE, etc.
├── train_and_evaluate.py      # Training and evaluation script
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── outputs/                   # Generated outputs
├── checkpoints/               # Model checkpoints
└── data/                      # Datasets (not included)
```

## 🔬 Implementation Details

### Algorithm 1: PGCap Captioning Process

The main pipeline implemented in `PGCapFramework.__call__()`:

1. Encode image with vision encoder
2. Generate initial caption with base LVLM
3. Identify object tokens using spaCy
4. Compute Groundedness Score for each object token
5. Flag tokens below threshold as hallucinations
6. Pass caption + mask to LoRA re-writer
7. Generate final corrected caption

### Algorithm 2: Groundedness Score Calculation

Implemented in `GroundednessScoreModule`:

1. Register hooks on target layer
2. Forward pass to get activations and logits
3. Backward pass to compute gradients
4. Compute importance weights α via global average pooling
5. Generate saliency map: M = ReLU(Σ α·A)
6. Calculate GS as ratio of top-k energy to total energy

## 🛠️ Customization

### Using Different Base LVLMs

To use a custom LVLM, implement the required interface:

```python
class CustomLVLM:
    def encode_images(self, images):
        # Return visual embeddings
        pass
    
    def generate(self, embeddings, **kwargs):
        # Return generated tokens and logits
        pass
    
    # Ensure model has vision_tower or visual_encoder attribute
```

### Custom Datasets

Implement the `Dataset` interface:

```python
from torch.utils.data import Dataset

class CustomDataset(Dataset):
    def __init__(self, data_path):
        # Load your data
        pass
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return {
            'image': image,
            'captions': captions,
            'image_id': image_id
        }
```

## 🐛 Troubleshooting

### Common Issues

**1. CUDA Out of Memory**
- Reduce batch size: `--batch_size 8`
- Use gradient checkpointing
- Reduce max sequence length

**2. Slow Training**
- Enable mixed precision training (add to code)
- Use multiple GPUs with DataParallel
- Reduce number of training samples

**3. Low Groundedness Scores**
- Adjust threshold: `--threshold 0.3`
- Change target layer for Grad-CAM
- Verify model is in eval mode

**4. Import Errors**
- Ensure all dependencies installed: `pip install -r requirements.txt`
- Install spaCy model: `python -m spacy download en_core_web_sm`
- Check Python version (3.8+)

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{pgcap2025,
  title={PGCap: Post-hoc Grounding for Visually-Faithful Image Captioning},
  author={Your Name},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2025}
}
```

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📧 Contact

For questions or issues, please:
- Open an issue on GitHub
- Contact: your.email@university.edu

## 🙏 Acknowledgments

- Base LVLM implementations: LLaVA, InstructBLIP
- Grad-CAM implementation: pytorch-grad-cam
- COCO evaluation tools: pycocotools, pycocoevalcap
- Parameter-efficient fine-tuning: Hugging Face PEFT library

## 📚 References

Key papers and resources:

1. LLaVA: Visual Instruction Tuning
2. InstructBLIP: Towards General-purpose Vision-Language Models
3. Grad-CAM: Visual Explanations from Deep Networks
4. LoRA: Low-Rank Adaptation of Large Language Models
5. CHAIR: Object Hallucination in Image Captioning
6. POPE: Evaluating Object Hallucination in Vision-Language Models

---

**Built with ❤️ for advancing visually-faithful image captioning**
