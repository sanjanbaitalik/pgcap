# Debugging Caption Rewriting (initial_caption == final_caption)

## 🔍 Problem

You reported that all captions remain unchanged after PGCap processing:
```python
initial_caption == final_caption  # This shouldn't happen!
```

## 🎯 Root Causes

There are 4 possible reasons why caption rewriting isn't working:

### 1. **High Groundedness Scores** (Most Likely)
All words scored above the threshold (0.35), so nothing was flagged as hallucination.

### 2. **LoRA Not Loaded/Trained**
The rewriter module doesn't have proper weights to generate corrections.

### 3. **Hallucination Mask Empty**
The intelligent scoring isn't detecting any hallucination-prone words.

### 4. **Rewriting Logic Issue**
The smart rewriting function isn't being called or has a bug.

## 🔧 Diagnostic Steps

### Step 1: Check Groundedness Score Distribution

Add this cell right after evaluation:

```python
# Cell: Diagnostic - Check groundedness scores
import json
import numpy as np
import matplotlib.pyplot as plt

with open('/content/pgcap_results.json', 'r') as f:
    results = json.load(f)

# Extract all groundedness scores
all_scores = []
for r in results:
    if 'word_scores' in r and r['word_scores']:
        all_scores.extend(r['word_scores'].values())

if all_scores:
    all_scores = np.array(all_scores)
    
    print("="*60)
    print("GROUNDEDNESS SCORE DISTRIBUTION")
    print("="*60)
    print(f"Total words scored: {len(all_scores)}")
    print(f"Mean score: {all_scores.mean():.4f}")
    print(f"Std dev: {all_scores.std():.4f}")
    print(f"Min score: {all_scores.min():.4f}")
    print(f"Max score: {all_scores.max():.4f}")
    print(f"\nPercentiles:")
    for p in [10, 25, 50, 75, 90, 95, 99]:
        print(f"  {p}th: {np.percentile(all_scores, p):.4f}")
    
    # Count below threshold
    threshold = 0.35
    below_thresh = (all_scores < threshold).sum()
    print(f"\n❗ Words below threshold ({threshold}): {below_thresh}/{len(all_scores)} ({below_thresh/len(all_scores)*100:.1f}%)")
    
    # Histogram
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.hist(all_scores, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    plt.axvline(threshold, color='red', linestyle='--', linewidth=2, label=f'Threshold={threshold}')
    plt.xlabel('Groundedness Score', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Distribution of Groundedness Scores', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.hist(all_scores, bins=50, color='steelblue', alpha=0.7, edgecolor='black', cumulative=True, density=True)
    plt.axvline(threshold, color='red', linestyle='--', linewidth=2, label=f'Threshold={threshold}')
    plt.axhline(0.5, color='gray', linestyle=':', alpha=0.5)
    plt.xlabel('Groundedness Score', fontsize=12)
    plt.ylabel('Cumulative Probability', fontsize=12)
    plt.title('Cumulative Distribution', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/content/groundedness_distribution.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\n💾 Distribution plot saved to: /content/groundedness_distribution.png")
    
    # Diagnosis
    print("\n" + "="*60)
    print("DIAGNOSIS")
    print("="*60)
    
    if below_thresh == 0:
        print("🔴 PROBLEM FOUND: No words below threshold!")
        print("\n   All groundedness scores are too high.")
        print("   The model thinks every word is well-grounded.")
        print("\n   SOLUTIONS:")
        print("   1. Lower the threshold (try 0.25 or 0.20)")
        print("   2. Use adaptive threshold (median or mean - 1 std)")
        print("   3. Check if Grad-CAM is working correctly")
    elif below_thresh < 10:
        print("🟡 MARGINAL: Very few words below threshold")
        print(f"\n   Only {below_thresh} words flagged across {len(results)} captions.")
        print("   This may not trigger enough rewrites.")
        print("\n   SOLUTION: Consider lowering threshold to 0.25")
    else:
        print("🟢 Threshold seems appropriate")
        print("\n   Other issue - check rewriting logic (see Step 2)")
        
else:
    print("❌ No groundedness scores found in results!")
    print("   The scoring module may not be running.")
```

### Step 2: Check Caption Changes

```python
# Cell: Diagnostic - Analyze caption changes
changed_count = 0
unchanged_count = 0

changed_examples = []
unchanged_examples = []

for r in results:
    if r['initial_caption'] != r['final_caption']:
        changed_count += 1
        changed_examples.append(r)
    else:
        unchanged_count += 1
        unchanged_examples.append(r)

print("="*60)
print("CAPTION REWRITING ANALYSIS")
print("="*60)
print(f"Total captions: {len(results)}")
print(f"Changed: {changed_count} ({changed_count/len(results)*100:.1f}%)")
print(f"Unchanged: {unchanged_count} ({unchanged_count/len(results)*100:.1f}%)")

if changed_count > 0:
    print("\n✅ Caption rewriting IS working!")
    print("\nExamples of changes:")
    for i, r in enumerate(changed_examples[:3]):
        print(f"\n--- Example {i+1} ---")
        print(f"Image ID: {r['image_id']}")
        print(f"Initial:  {r['initial_caption']}")
        print(f"Final:    {r['final_caption']}")
        if 'word_scores' in r:
            low_scores = {w: s for w, s in r['word_scores'].items() if s < 0.35}
            if low_scores:
                print(f"Low-scored words: {low_scores}")
else:
    print("\n❌ NO CAPTIONS CHANGED!")
    print("\nShowing examples of unchanged captions:")
    for i, r in enumerate(unchanged_examples[:3]):
        print(f"\n--- Example {i+1} ---")
        print(f"Image ID: {r['image_id']}")
        print(f"Caption:  {r['initial_caption']}")
        if 'word_scores' in r and r['word_scores']:
            scores = r['word_scores']
            min_word = min(scores, key=scores.get)
            min_score = scores[min_word]
            avg_score = np.mean(list(scores.values()))
            print(f"Average score: {avg_score:.4f}")
            print(f"Min score: {min_score:.4f} (word: '{min_word}')")
        else:
            print("⚠️ No word scores available")
```

### Step 3: Check LoRA Weights

```python
# Cell: Check if LoRA is properly loaded
import torch

# Check if model has LoRA parameters
has_lora = False
lora_params = []

for name, param in model.named_parameters():
    if 'lora' in name.lower():
        has_lora = True
        lora_params.append((name, param.shape, param.requires_grad))

print("="*60)
print("LoRA PARAMETER CHECK")
print("="*60)

if has_lora:
    print(f"✅ LoRA parameters found: {len(lora_params)}")
    print("\nLoRA layers:")
    for name, shape, grad in lora_params[:10]:  # Show first 10
        grad_status = "trainable" if grad else "frozen"
        print(f"  {name}: {shape} ({grad_status})")
    
    # Check if parameters are non-zero
    first_lora_param = lora_params[0][0]
    param_tensor = dict(model.named_parameters())[first_lora_param]
    param_norm = param_tensor.norm().item()
    print(f"\nParameter norm: {param_norm:.4f}")
    
    if param_norm < 1e-6:
        print("⚠️ WARNING: LoRA parameters seem to be near zero (not trained?)")
    else:
        print("✅ LoRA parameters have non-zero values")
        
else:
    print("❌ No LoRA parameters found!")
    print("\nPossible causes:")
    print("1. LoRA not added to model")
    print("2. LoRA training not completed")
    print("3. LoRA weights not loaded from checkpoint")
```

## 🛠️ Solutions

### Solution 1: Lower the Threshold

If scores are too high, lower the threshold:

```python
# In your evaluation loop, modify the groundedness scorer:
groundedness_scorer = GroundednessScoreModule(
    model=model,
    processor=processor,
    threshold=0.25,  # Lower from 0.35
    layer_name='vision_model'  # Ensure correct layer
)
```

### Solution 2: Use Adaptive Threshold

Instead of fixed threshold, use statistics:

```python
# Add this to your GroundednessScoreModule
def compute_adaptive_threshold(self, word_scores):
    """Use median - 1*std as threshold"""
    scores = np.array(list(word_scores.values()))
    adaptive_thresh = scores.mean() - scores.std()
    # Clip to reasonable range
    adaptive_thresh = np.clip(adaptive_thresh, 0.15, 0.45)
    return adaptive_thresh

# Then in scoring:
word_scores = self._compute_word_scores(...)
adaptive_threshold = self.compute_adaptive_threshold(word_scores)
hallucination_mask = {w: (s < adaptive_threshold) for w, s in word_scores.items()}
```

### Solution 3: Force Rewriting for Testing

To verify rewriter works, force some rewrites:

```python
# Temporary test: Force rewrite first few words
def test_rewriter(caption, rewriter, model, processor):
    """Force rewrite first 3 words to test if rewriter works"""
    words = caption.split()
    
    # Create fake hallucination mask
    hallucination_mask = {words[i]: True for i in range(min(3, len(words)))}
    
    print(f"Original: {caption}")
    print(f"Forcing rewrite of: {list(hallucination_mask.keys())}")
    
    # Call rewriter
    rewritten = rewriter.forward(
        caption=caption,
        hallucination_mask=hallucination_mask,
        image=None  # Add image tensor if needed
    )
    
    print(f"Rewritten: {rewritten}")
    return rewritten

# Test on first caption
test_caption = results[0]['initial_caption']
test_rewriter(test_caption, rewriter_module, model, processor)
```

### Solution 4: Enable Debug Logging

Add detailed logging to your evaluation loop:

```python
# In your evaluation loop, add logging:
for idx, batch in enumerate(eval_dataloader):
    # ... existing code ...
    
    # After scoring
    print(f"\n--- Image {idx} ---")
    print(f"Caption: {initial_caption[:80]}...")
    
    if word_scores:
        low_scores = {w: s for w, s in word_scores.items() if s < 0.35}
        print(f"Low-scored words ({len(low_scores)}): {low_scores}")
        
        if hallucination_mask:
            flagged = [w for w, is_hal in hallucination_mask.items() if is_hal]
            print(f"Flagged for rewrite: {flagged}")
        else:
            print("⚠️ No words flagged for rewrite")
    else:
        print("⚠️ No word scores computed")
    
    # After rewriting
    if final_caption != initial_caption:
        print(f"✅ Caption changed!")
        print(f"   New: {final_caption[:80]}...")
    else:
        print(f"❌ Caption unchanged")
```

## 📊 Expected Behavior

### Normal Case (Working):
- **15-30%** of captions should be rewritten
- **5-15%** of words should score below threshold
- Rewritten captions should be **slightly shorter** (removing hallucinated details)

### If Not Working:

| Symptom | Likely Cause | Solution |
|---------|--------------|----------|
| All scores > 0.5 | Grad-CAM too positive | Check vision encoder layer |
| All scores > 0.35 | Threshold too high | Lower to 0.25 or use adaptive |
| Scores computed but no rewrites | LoRA not loaded | Check LoRA parameters |
| No scores computed | Grad-CAM failing | Check `use_gradcam=True` flag |
| Error in rewriting | Rewriter bug | Add debug prints in rewriter |

## 🎯 Quick Test

Run this complete diagnostic:

```python
# Cell: Complete diagnostic script
def diagnose_pgcap_rewriting():
    """Complete diagnostic for caption rewriting issues"""
    
    print("="*70)
    print(" "*20 + "PGCap Rewriting Diagnostic")
    print("="*70)
    
    # Load results
    with open('/content/pgcap_results.json', 'r') as f:
        results = json.load(f)
    
    # 1. Caption change rate
    changed = sum(1 for r in results if r['initial_caption'] != r['final_caption'])
    print(f"\n1️⃣ Caption Change Rate: {changed}/{len(results)} ({changed/len(results)*100:.1f}%)")
    
    if changed == 0:
        print("   ❌ PROBLEM: No captions changed")
    elif changed < len(results) * 0.1:
        print("   ⚠️ WARNING: Very few captions changed (< 10%)")
    else:
        print("   ✅ OK: Reasonable change rate")
    
    # 2. Score distribution
    all_scores = []
    for r in results:
        if 'word_scores' in r and r['word_scores']:
            all_scores.extend(r['word_scores'].values())
    
    if all_scores:
        all_scores = np.array(all_scores)
        below_35 = (all_scores < 0.35).sum()
        below_30 = (all_scores < 0.30).sum()
        below_25 = (all_scores < 0.25).sum()
        
        print(f"\n2️⃣ Score Distribution:")
        print(f"   Mean: {all_scores.mean():.4f}, Min: {all_scores.min():.4f}, Max: {all_scores.max():.4f}")
        print(f"   Words < 0.35: {below_35} ({below_35/len(all_scores)*100:.1f}%)")
        print(f"   Words < 0.30: {below_30} ({below_30/len(all_scores)*100:.1f}%)")
        print(f"   Words < 0.25: {below_25} ({below_25/len(all_scores)*100:.1f}%)")
        
        if below_35 == 0:
            print("   ❌ PROBLEM: No words below threshold")
            recommended_thresh = np.percentile(all_scores, 20)  # 20th percentile
            print(f"   💡 RECOMMENDATION: Use threshold = {recommended_thresh:.3f}")
        else:
            print("   ✅ OK: Some words below threshold")
    else:
        print("\n2️⃣ ❌ PROBLEM: No groundedness scores found")
    
    # 3. LoRA check
    print(f"\n3️⃣ LoRA Status:")
    has_lora = any('lora' in name.lower() for name, _ in model.named_parameters())
    
    if has_lora:
        print("   ✅ LoRA parameters present")
    else:
        print("   ❌ PROBLEM: No LoRA parameters found")
    
    # 4. Recommendations
    print("\n" + "="*70)
    print("RECOMMENDATIONS")
    print("="*70)
    
    if changed == 0 and below_35 == 0:
        print("\n🎯 PRIMARY ISSUE: Threshold too high")
        print("   ACTION: Lower threshold to 0.25 or use adaptive thresholding")
    elif changed == 0 and below_35 > 0:
        print("\n🎯 PRIMARY ISSUE: Rewriter not working despite low scores")
        print("   ACTION: Check LoRA loading and rewriter forward() function")
    elif changed > 0:
        print("\n✅ System working correctly!")
        print(f"   {changed} captions successfully rewritten")
    
    print("\n" + "="*70)

diagnose_pgcap_rewriting()
```

## 📚 Reference: PGCap Paper Stats

From original paper (LLaVA):
- **~25%** of captions rewritten
- **~18%** of words scored below threshold
- Threshold: **0.35** (but LLaVA may have different score distribution)

**InstructBLIP may need different threshold due to different vision encoder!**

---

**Run the diagnostics above to identify and fix your specific issue.** 🔧

