# QUICK FIX: Add These Cells to Your Notebook

## 🚀 For Immediate Use

Copy these cells **exactly** into your Colab notebook after evaluation.

---

## Cell 1: Install Dependencies

```python
# Install evaluation packages
!pip install pycocoevalcap pycocotools nltk -q

import nltk
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

print("✓ Dependencies installed")
```

---

## Cell 2: Upload Updated Files

```python
# Upload the updated files
from google.colab import files

print("Upload these 2 files:")
print("1. evaluation_metrics.py")
print("2. dataset_loaders.py")

uploaded = files.upload()

# Move to instructblip folder
!mkdir -p /content/instructblip
for filename in uploaded.keys():
    !mv "{filename}" /content/instructblip/

print("\n✓ Files uploaded and moved to /content/instructblip/")
```

---

## Cell 3: Import Evaluation Module

```python
# Import evaluation functions
import sys
sys.path.insert(0, '/content/instructblip')

from evaluation_metrics import (
    evaluate_pope,
    evaluate_chair,
    evaluate_coco_metrics,
    load_coco_objects,
    print_metrics_summary
)

print("✓ Evaluation module loaded")
```

---

## Cell 4: Run Complete Evaluation

```python
# Complete evaluation with all metrics
import json
import numpy as np
from pycocotools.coco import COCO

# ============================================================================
# LOAD DATA
# ============================================================================
results_file = '/content/pgcap_results.json'
coco_instances = '/content/data/coco/annotations/instances_val2017.json'
coco_captions = '/content/data/coco/annotations/captions_val2017.json'

with open(results_file, 'r') as f:
    results = json.load(f)

print(f"Loaded {len(results)} results\n")

# ============================================================================
# 1. CHAIR METRICS
# ============================================================================
print("="*70)
print("1️⃣ CHAIR - Caption Hallucination Assessment")
print("="*70)

image_to_objects = load_coco_objects(coco_instances)

# Initial captions
initial_preds = [{'image_id': r['image_id'], 'caption': r['initial_caption']}
                 for r in results if 'initial_caption' in r]
chair_initial = evaluate_chair(initial_preds, image_to_objects)

print("\n📝 Initial Captions:")
print(f"  CHAIRs: {chair_initial['chair_s']:.4f}")
print(f"  CHAIRi: {chair_initial['chair_i']:.4f}")
print(f"  Captions with hallucinations: {chair_initial['captions_with_hallucinations']}/{chair_initial['total_captions']}")

# Final captions
final_preds = [{'image_id': r['image_id'], 'caption': r['final_caption']}
               for r in results if 'final_caption' in r]
chair_final = evaluate_chair(final_preds, image_to_objects)

print("\n✨ Final Captions (After PGCap):")
print(f"  CHAIRs: {chair_final['chair_s']:.4f}")
print(f"  CHAIRi: {chair_final['chair_i']:.4f}")
print(f"  Captions with hallucinations: {chair_final['captions_with_hallucinations']}/{chair_final['total_captions']}")

if chair_initial['chair_s'] > 0:
    improvement = (chair_initial['chair_s'] - chair_final['chair_s']) / chair_initial['chair_s'] * 100
    print(f"\n🎯 CHAIRs Improvement: {improvement:.1f}%")

# ============================================================================
# 2. COCO CAPTION METRICS
# ============================================================================
print("\n" + "="*70)
print("2️⃣ COCO Caption Quality Metrics")
print("="*70)

coco_caps = COCO(coco_captions)
references = {}
for img_id in coco_caps.imgs.keys():
    ann_ids = coco_caps.getAnnIds(imgIds=img_id)
    anns = coco_caps.loadAnns(ann_ids)
    references[img_id] = [ann['caption'] for ann in anns]

print(f"Loaded {len(references)} reference captions")

# Initial
print("\n📝 Initial Captions:")
coco_initial = evaluate_coco_metrics(initial_preds, references)
print(f"  CIDEr:   {coco_initial['CIDEr']:.2f}")
print(f"  SPICE:   {coco_initial['SPICE']:.2f}")
print(f"  BLEU-4:  {coco_initial['BLEU-4']:.4f}")
print(f"  METEOR:  {coco_initial['METEOR']:.4f}")

# Final
print("\n✨ Final Captions (After PGCap):")
coco_final = evaluate_coco_metrics(final_preds, references)
print(f"  CIDEr:   {coco_final['CIDEr']:.2f}")
print(f"  SPICE:   {coco_final['SPICE']:.2f}")
print(f"  BLEU-4:  {coco_final['BLEU-4']:.4f}")
print(f"  METEOR:  {coco_final['METEOR']:.4f}")

# ============================================================================
# 3. SAVE METRICS
# ============================================================================
all_metrics = {
    'CHAIR_initial': chair_initial,
    'CHAIR_final': chair_final,
    'COCO_initial': coco_initial,
    'COCO_final': coco_final
}

with open('/content/evaluation_metrics.json', 'w') as f:
    json.dump(all_metrics, f, indent=2)

print("\n💾 Metrics saved to: /content/evaluation_metrics.json")
print("\n" + "="*70)
print("✅ EVALUATION COMPLETE!")
print("="*70)
```

---

## Cell 5: Visualize Results

```python
# Create visualization
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# CHAIR comparison
ax = axes[0]
metrics = ['CHAIRs', 'CHAIRi']
initial = [chair_initial['chair_s'], chair_initial['chair_i']]
final = [chair_final['chair_s'], chair_final['chair_i']]

x = np.arange(len(metrics))
width = 0.35

ax.bar(x - width/2, initial, width, label='Initial', color='#ff7f0e', alpha=0.8)
ax.bar(x + width/2, final, width, label='After PGCap', color='#2ca02c', alpha=0.8)
ax.set_ylabel('Score (lower is better)')
ax.set_title('CHAIR - Hallucination Reduction', fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()
ax.grid(axis='y', alpha=0.3)

# COCO metrics
ax = axes[1]
metrics = ['CIDEr', 'SPICE', 'BLEU-4']
initial = [coco_initial['CIDEr']/100, coco_initial['SPICE'], coco_initial['BLEU-4']]
final = [coco_final['CIDEr']/100, coco_final['SPICE'], coco_final['BLEU-4']]

x = np.arange(len(metrics))
ax.bar(x - width/2, initial, width, label='Initial', color='#ff7f0e', alpha=0.8)
ax.bar(x + width/2, final, width, label='After PGCap', color='#2ca02c', alpha=0.8)
ax.set_ylabel('Score (higher is better)')
ax.set_title('COCO Caption Quality', fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('/content/evaluation_summary.png', dpi=150, bbox_inches='tight')
plt.show()

print("✓ Visualization saved to: /content/evaluation_summary.png")
```

---

## Cell 6: Print Markdown Table

```python
# Generate table for paper
print("\n## Evaluation Results Table\n")
print("| Metric | Initial | After PGCap | Change |")
print("|--------|---------|-------------|--------|")

chair_change = ((chair_initial['chair_s'] - chair_final['chair_s']) / chair_initial['chair_s'] * 100) if chair_initial['chair_s'] > 0 else 0
print(f"| CHAIRs | {chair_initial['chair_s']:.4f} | {chair_final['chair_s']:.4f} | {chair_change:+.1f}% |")
print(f"| CHAIRi | {chair_initial['chair_i']:.4f} | {chair_final['chair_i']:.4f} | - |")

cider_change = ((coco_final['CIDEr'] - coco_initial['CIDEr']) / coco_initial['CIDEr'] * 100) if coco_initial['CIDEr'] > 0 else 0
print(f"| CIDEr | {coco_initial['CIDEr']:.2f} | {coco_final['CIDEr']:.2f} | {cider_change:+.1f}% |")
print(f"| SPICE | {coco_initial['SPICE']:.2f} | {coco_final['SPICE']:.2f} | - |")
print(f"| BLEU-4 | {coco_initial['BLEU-4']:.4f} | {coco_final['BLEU-4']:.4f} | - |")
print(f"| METEOR | {coco_initial['METEOR']:.4f} | {coco_final['METEOR']:.4f} | - |")

print("\n✓ Copy this table to your paper/report")
```

---

## Cell 7: Debug Caption Rewriting (Optional)

```python
# Check if caption rewriting is working
changed = sum(1 for r in results if r['initial_caption'] != r['final_caption'])
total = len(results)

print("="*70)
print("CAPTION REWRITING STATUS")
print("="*70)
print(f"Captions changed: {changed}/{total} ({changed/total*100:.1f}%)")

if changed == 0:
    print("\n⚠️ NO CAPTIONS WERE REWRITTEN!")
    print("\nDebugging info:")
    
    # Check scores
    all_scores = []
    for r in results:
        if 'word_scores' in r and r['word_scores']:
            all_scores.extend(r['word_scores'].values())
    
    if all_scores:
        all_scores = np.array(all_scores)
        print(f"  Mean score: {all_scores.mean():.4f}")
        print(f"  Min score: {all_scores.min():.4f}")
        print(f"  Words < 0.35: {(all_scores < 0.35).sum()}")
        print(f"  Words < 0.30: {(all_scores < 0.30).sum()}")
        print(f"  Words < 0.25: {(all_scores < 0.25).sum()}")
        
        if (all_scores < 0.35).sum() == 0:
            print("\n  🔴 ISSUE: All scores above threshold (0.35)")
            print("  💡 SOLUTION: Lower threshold to 0.25 in next evaluation")
    else:
        print("  ❌ No groundedness scores found")
        print("  💡 CHECK: Is use_gradcam=True in evaluation?")
else:
    print(f"\n✅ Caption rewriting is working!")
    print(f"\nExample changes:")
    
    examples = [r for r in results if r['initial_caption'] != r['final_caption']][:3]
    for i, r in enumerate(examples):
        print(f"\n{i+1}. Image {r['image_id']}:")
        print(f"   Initial: {r['initial_caption'][:80]}...")
        print(f"   Final:   {r['final_caption'][:80]}...")
```

---

## 📌 Usage Instructions

1. **Run cells 1-3** to set up environment
2. **Run cell 4** to compute all metrics (takes 5-10 minutes)
3. **Run cells 5-6** for visualization and table
4. **Run cell 7** if caption rewriting isn't working

## 🎯 Expected Output

After running, you should see:

```
✅ EVALUATION COMPLETE!

CHAIR:
  Initial CHAIRs: 0.1234
  Final CHAIRs: 0.0890  (↓28% improvement)
  
COCO:
  Initial CIDEr: 118.45
  Final CIDEr: 121.23  (↑2.3% improvement)
```

## ⚠️ If Something Fails

### SPICE Takes Too Long
- Press Ctrl+C to stop
- SPICE uses Stanford CoreNLP (slow)
- Can skip SPICE if needed

### pycocoevalcap Import Error
```python
!pip uninstall pycocoevalcap -y
!pip install git+https://github.com/salaniz/pycocoevalcap.git
```

### CHAIR Gives Wrong Results
- Check that `image_id` in results matches COCO image IDs
- Should be integer, not filename

### Memory Error
- Reduce batch size in evaluation
- Process results in chunks

---

**These cells are ready to copy-paste directly into your notebook!** 🚀
