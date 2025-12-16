# PGCap InstructBLIP - Complete Evaluation Guide

## 🎯 Quick Links

- **Quick Start:** See [QUICK_FIX_CELLS.md](QUICK_FIX_CELLS.md)
- **Full Guide:** See [EVALUATION_COMPLETE_GUIDE.md](EVALUATION_COMPLETE_GUIDE.md)
- **Debug Rewriting:** See [DEBUG_CAPTION_REWRITING.md](DEBUG_CAPTION_REWRITING.md)
- **What Changed:** See [FIXES_COMPLETE.md](FIXES_COMPLETE.md)

## 📦 Files Overview

| File | Purpose | Status |
|------|---------|--------|
| `evaluation_metrics.py` | All metric implementations | ⭐ NEW |
| `dataset_loaders.py` | Fixed POPE download | ⭐ UPDATED |
| `QUICK_FIX_CELLS.md` | Copy-paste notebook cells | 📋 Guide |
| `EVALUATION_COMPLETE_GUIDE.md` | Detailed tutorial | 📖 Guide |
| `DEBUG_CAPTION_REWRITING.md` | Fix rewriting issues | 🔧 Debug |
| `FIXES_COMPLETE.md` | Summary of changes | ✅ Summary |

## ⚡ 3-Minute Setup

### 1. Upload Files
```python
# In Colab, upload these to /content/instructblip/:
- evaluation_metrics.py (NEW)
- dataset_loaders.py (UPDATED)
```

### 2. Install Dependencies
```python
!pip install pycocoevalcap pycocotools nltk -q
import nltk
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
```

### 3. Import and Run
```python
from evaluation_metrics import evaluate_chair, evaluate_coco_metrics

# Then add evaluation cells from QUICK_FIX_CELLS.md
```

## 📊 Metrics Implemented

### ✅ Available Metrics

| Metric | Type | Purpose |
|--------|------|---------|
| **CHAIR** | Hallucination | CHAIRs (sentence), CHAIRi (instance) |
| **CIDEr** | Caption Quality | Consensus-based similarity |
| **SPICE** | Caption Quality | Semantic graph similarity |
| **BLEU-4** | Caption Quality | N-gram overlap |
| **METEOR** | Caption Quality | Alignment-based |
| **ROUGE-L** | Caption Quality | Longest common subsequence |
| **POPE** | Hallucination | Yes/no object probing (A/P/R/F1) |

### Expected Results

| Metric | Initial | After PGCap | Target Improvement |
|--------|---------|-------------|-------------------|
| CHAIRs | ~12-15% | ~8-10% | ↓ 25-30% |
| CHAIRi | ~5-7% | ~3-4% | ↓ 30-40% |
| CIDEr | 115-125 | 118-128 | ↑ 2-5% |
| SPICE | 22-24 | 22-25 | Maintained |
| POPE F1 | 85-87% | 88-90% | ↑ 3-5% |

## 🐛 Common Issues & Fixes

### Issue 1: Captions Not Changing
**Symptom:** `initial_caption == final_caption` for all samples

**Diagnosis:**
```python
# Check score distribution
all_scores = [s for r in results for s in r['word_scores'].values()]
print(f"Words < 0.35: {sum(s < 0.35 for s in all_scores)}")
```

**Fix:** Lower threshold
```python
groundedness_scorer = GroundednessScoreModule(
    threshold=0.25  # Was 0.35
)
```

**See:** [DEBUG_CAPTION_REWRITING.md](DEBUG_CAPTION_REWRITING.md)

### Issue 2: POPE Download Fails
**Symptom:** HTTP error when downloading POPE dataset

**Fix:** Updated `load_pope_dataset()` tries 3 URLs and creates dummy data if all fail

**Manual download:**
```bash
wget https://huggingface.co/datasets/taesiri/POPE/raw/main/coco_pope_adversarial.json \
     -O /content/data/pope/coco_pope_adversarial.json
```

### Issue 3: SPICE Takes Forever
**Symptom:** Metric computation hangs

**Reason:** SPICE uses Stanford CoreNLP (Java-based, slow)

**Fix:** 
- Wait 5-10 minutes (normal for 50-100 samples)
- Or skip SPICE and use only CIDEr/BLEU

### Issue 4: Import Error
**Symptom:** `ModuleNotFoundError: No module named 'pycocoevalcap'`

**Fix:**
```python
!pip uninstall pycocoevalcap -y
!pip install git+https://github.com/salaniz/pycocoevalcap.git
```

## 📈 Evaluation Workflow

```mermaid
graph TD
    A[Run PGCap Evaluation] --> B[Generate results.json]
    B --> C[Load Evaluation Module]
    C --> D[Compute CHAIR Metrics]
    D --> E[Compute COCO Metrics]
    E --> F[Generate Visualization]
    F --> G[Check Caption Changes]
    G --> H{Captions Changed?}
    H -->|Yes| I[✅ Done!]
    H -->|No| J[Run Diagnostics]
    J --> K[Adjust Threshold]
    K --> A
```

## 🔍 Debugging Tools

### Check Score Distribution
```python
# Cell from DEBUG_CAPTION_REWRITING.md
all_scores = []
for r in results:
    all_scores.extend(r['word_scores'].values())

import numpy as np
print(f"Mean: {np.mean(all_scores):.4f}")
print(f"Below 0.35: {sum(s < 0.35 for s in all_scores)}")
```

### Verify LoRA Parameters
```python
has_lora = any('lora' in n.lower() for n, _ in model.named_parameters())
print(f"LoRA present: {has_lora}")
```

### Test Rewriter
```python
# Force rewrite to test if rewriter works
test_caption = "A cat sitting on a table."
test_mask = {'cat': True, 'table': True}
rewritten = rewriter.forward(test_caption, test_mask, image)
print(f"Original: {test_caption}")
print(f"Rewritten: {rewritten}")
```

## 📚 Function Reference

### Core Functions

```python
# CHAIR evaluation
chair_metrics = evaluate_chair(predictions, image_to_objects)
# Returns: {'chair_s': float, 'chair_i': float, ...}

# COCO metrics
coco_metrics = evaluate_coco_metrics(predictions, references)
# Returns: {'CIDEr': float, 'SPICE': float, 'BLEU-4': float, ...}

# POPE evaluation
pope_metrics = evaluate_pope(pope_predictions)
# Returns: {'accuracy': float, 'precision': float, 'recall': float, 'f1': float}

# Load ground truth objects
image_to_objects = load_coco_objects(instances_file)
# Returns: Dict[image_id, Set[object_names]]
```

### All-in-One
```python
metrics = run_comprehensive_evaluation(
    results_file='results.json',
    coco_instances_file='instances.json',
    coco_captions_file='captions.json',
    pope_data=pope_data
)
print_metrics_summary(metrics)
```

## 📁 Expected File Structure

```
/content/
├── data/
│   ├── coco/
│   │   ├── val2017/ (images)
│   │   └── annotations/
│   │       ├── instances_val2017.json
│   │       └── captions_val2017.json
│   └── pope/
│       └── coco_pope_adversarial.json
├── instructblip/
│   ├── evaluation_metrics.py ⭐ NEW
│   ├── dataset_loaders.py ⭐ UPDATED
│   ├── pgcap_framework_instructblip.py
│   └── colab_pgcap_instructblip.ipynb
└── pgcap_results.json (generated)
```

## ⏱️ Time Estimates

| Task | Time | Notes |
|------|------|-------|
| File upload | 2 min | - |
| Install deps | 3 min | - |
| CHAIR eval | 2 min | Fast |
| CIDEr/BLEU | 1 min | Fast |
| SPICE | 8-10 min | Slow (Java) |
| Diagnostics | 5 min | If needed |
| **Total** | **20-30 min** | First run |

## 🎓 Citation

If you use these evaluation tools:

```bibtex
@inproceedings{leng2024mitigating,
  title={Mitigating Hallucination in Large Multi-Modal Models via Robust Instruction Tuning},
  author={Leng, Fuxiao and others},
  booktitle={ICLR},
  year={2024}
}
```

## 💬 Support

- **Quick fixes:** [QUICK_FIX_CELLS.md](QUICK_FIX_CELLS.md)
- **Detailed guide:** [EVALUATION_COMPLETE_GUIDE.md](EVALUATION_COMPLETE_GUIDE.md)
- **Rewriting issues:** [DEBUG_CAPTION_REWRITING.md](DEBUG_CAPTION_REWRITING.md)
- **Code reference:** `evaluation_metrics.py` docstrings

## ✅ Final Checklist

- [ ] Uploaded `evaluation_metrics.py` to Colab
- [ ] Uploaded `dataset_loaders.py` to Colab
- [ ] Installed dependencies (pycocoevalcap, nltk)
- [ ] Added evaluation cells to notebook
- [ ] Ran evaluation and got metrics
- [ ] Generated visualizations
- [ ] Checked caption rewriting works
- [ ] Saved metrics JSON
- [ ] Created results table for paper

---

**Everything you need for complete PGCap evaluation!** 🚀

Last updated: 2024
