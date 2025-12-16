# Dataset Alternatives and Access Guide

## Quick Reference: HuggingFace Dataset Names

### ✅ Reliable Datasets (Always Available)

| Dataset | HuggingFace Name | Split | Purpose |
|---------|------------------|-------|---------|
| **COCO** | Manual download | val2014 | Core evaluation - caption quality |
| **POPE** | Manual download | N/A | Object hallucination detection |

### ⚠️ Optional Datasets (May Need Alternatives)

#### VizWiz
**Purpose:** Challenging real-world images from blind users

| Source | Dataset Name | Split | Notes |
|--------|--------------|-------|-------|
| Primary | `Multimodal-Fatima/VizWiz_train` | `train[:1%]` | Try this first |
| Alt 1 | `HuggingFaceM4/VizWiz` | `validation[:1%]` | Official HF mirror |
| Alt 2 | `nlphuji/flickr30k` | `test[:1%]` | Similar challenging images |
| Alt 3 | Manual | Download from [vizwiz.org](https://vizwiz.org) | Official source |

#### TextCaps
**Purpose:** Images with text reading comprehension

| Source | Dataset Name | Split | Notes |
|--------|--------------|-------|-------|
| Primary | `lmms-lab/TextCaps` | `train[:1%]` | Try this first |
| Alt 1 | `facebook/textcaps` | `validation[:1%]` | Official but may need access |
| Alt 2 | `HuggingFaceM4/TextVQA` | `train[:1%]` | Similar text-based dataset |
| Alt 3 | `scene_parse150` | `train[:1%]` | Alternative with text |

---

## Detailed Dataset Information

### COCO (MS-COCO)
**Always works** - Downloaded via direct wget, not HuggingFace

```python
# Images
!wget http://images.cocodataset.org/zips/val2014.zip
!unzip val2014.zip -d /content/data/coco/

# Annotations
!wget http://images.cocodataset.org/annotations/annotations_trainval2014.zip
!unzip annotations_trainval2014.zip -d /content/data/coco/
```

**What you get:**
- 40,504 validation images
- 5 captions per image
- Object instance annotations
- Used for: CHAIR, CIDEr, SPICE, TIGEr metrics

---

### POPE (Polling-based Object Probing Evaluation)
**Always works** - Downloaded from GitHub, not HuggingFace

```python
!wget https://github.com/RUCAIBox/POPE/raw/main/output/coco/coco_pope_adversarial.json
!wget https://github.com/RUCAIBox/POPE/raw/main/output/coco/coco_pope_popular.json
!wget https://github.com/RUCAIBox/POPE/raw/main/output/coco/coco_pope_random.json
```

**What you get:**
- 3 variants: adversarial, popular, random
- ~3,000 yes/no questions per variant
- Based on COCO images
- Used for: POPE Accuracy, Precision, Recall, F1

---

### VizWiz
**May require alternatives**

**Option 1: HuggingFace (Recommended)**
```python
from datasets import load_dataset

# Try primary
try:
    dataset = load_dataset("Multimodal-Fatima/VizWiz_train", split="train[:1%]")
except:
    # Try alternative
    dataset = load_dataset("HuggingFaceM4/VizWiz", split="validation[:1%]")
```

**Option 2: Official Website**
1. Visit: https://vizwiz.org/tasks-and-datasets/vqa/
2. Download VizWiz-VQA dataset
3. Upload to Google Drive
4. Load in Colab:
```python
!unzip /content/drive/MyDrive/vizwiz.zip -d /content/data/vizwiz/
```

**Option 3: Use Similar Dataset**
```python
# Flickr30k has challenging images
dataset = load_dataset("nlphuji/flickr30k", split="test[:1%]")
```

**What you get:**
- Images from blind users (low quality, unclear)
- Questions about images
- Tests robustness to challenging conditions
- Used for: Qualitative evaluation

---

### TextCaps
**May require alternatives**

**Option 1: HuggingFace (Try Multiple)**
```python
from datasets import load_dataset

# Try lmms-lab version
try:
    dataset = load_dataset("lmms-lab/TextCaps", split="train[:1%]")
except:
    try:
        # Try facebook version (may need HF login)
        dataset = load_dataset("facebook/textcaps", split="validation[:1%]")
    except:
        # Use TextVQA as alternative
        dataset = load_dataset("HuggingFaceM4/TextVQA", split="train[:1%]")
```

**Option 2: Official Source**
1. Visit: https://textvqa.org/textcaps/
2. Request access if needed
3. Download and upload to Google Drive

**Option 3: Use Similar Dataset**
```python
# TextVQA is similar (text + visual QA)
dataset = load_dataset("HuggingFaceM4/TextVQA", split="train[:1%]")
```

**What you get:**
- Images with visible text
- Captions describing text content
- Tests text reading + understanding
- Used for: Qualitative evaluation

---

## Common Dataset Access Issues

### Issue: "Dataset not found"
**Cause:** Dataset name changed or moved on HuggingFace

**Solutions:**
1. Search HuggingFace Hub: https://huggingface.co/datasets
2. Use alternative dataset name from table above
3. Download manually from official source

### Issue: "Access denied" or "Authentication required"
**Cause:** Dataset requires HuggingFace login

**Solution:**
```python
# Login to HuggingFace
from huggingface_hub import login
login()  # Will prompt for token

# Then download dataset
dataset = load_dataset("dataset_name")
```

Get token from: https://huggingface.co/settings/tokens

### Issue: "Dataset too large"
**Cause:** Downloading full dataset exceeds Colab limits

**Solution:**
```python
# Use smaller slice
dataset = load_dataset("name", split="train[:100]")  # Only 100 samples

# Or stream instead of download
dataset = load_dataset("name", split="train", streaming=True)
samples = list(dataset.take(100))
```

---

## Evaluation Impact by Dataset

### Critical for Paper (Must Have)
| Dataset | Metrics Provided | Impact if Missing |
|---------|------------------|-------------------|
| **COCO** | CHAIR, CIDEr, SPICE, TIGEr | ❌ Cannot complete evaluation |
| **POPE** | Accuracy, Precision, Recall, F1 | ❌ Missing key hallucination metric |

### Optional for Paper (Nice to Have)
| Dataset | Purpose | Impact if Missing |
|---------|---------|-------------------|
| **VizWiz** | Robustness demonstration | ⚠️ Less convincing generalization |
| **TextCaps** | Text grounding capability | ⚠️ Missing one capability demo |

**Bottom Line:** You can complete a full evaluation with just COCO + POPE. VizWiz and TextCaps add extra validation but aren't critical.

---

## Dataset Size Reference (1% Scale)

| Dataset | Full Size | 1% Size | Download Time | Storage |
|---------|-----------|---------|---------------|---------|
| COCO Images | 40,504 | ~50 | 10 min | 100 MB |
| COCO Annotations | N/A | N/A | 2 min | 500 MB |
| POPE | 9,000 | ~90 | 30 sec | 5 MB |
| VizWiz | 10,000 | ~100 | 3 min | 50 MB |
| TextCaps | 28,000 | ~280 | 5 min | 100 MB |
| **Total** | - | ~620 | ~20 min | ~755 MB |

---

## Quick Test: Verify Dataset Access

```python
# Run this to test which datasets you can access
from datasets import load_dataset

datasets_status = {}

# Test VizWiz
try:
    ds = load_dataset("Multimodal-Fatima/VizWiz_train", split="train[:10]")
    datasets_status['VizWiz'] = f"✓ Available ({len(ds)} samples)"
except Exception as e:
    datasets_status['VizWiz'] = f"✗ Failed: {str(e)[:50]}"

# Test TextCaps
try:
    ds = load_dataset("lmms-lab/TextCaps", split="train[:10]")
    datasets_status['TextCaps'] = f"✓ Available ({len(ds)} samples)"
except Exception as e:
    try:
        ds = load_dataset("HuggingFaceM4/TextVQA", split="train[:10]")
        datasets_status['TextCaps'] = f"✓ Alternative (TextVQA, {len(ds)} samples)"
    except:
        datasets_status['TextCaps'] = f"✗ Failed: {str(e)[:50]}"

# Print results
print("Dataset Availability Check:")
print("="*60)
for name, status in datasets_status.items():
    print(f"{name:15s}: {status}")
print("="*60)
```

---

## Recommendations

### For Quick Testing (Minimal Setup)
```python
# Use only COCO + POPE
# Skip VizWiz and TextCaps
# Get all main metrics in ~20 minutes
```

### For Complete Evaluation (Full Paper)
```python
# Use COCO + POPE (critical)
# Try VizWiz (use alternative if primary fails)
# Try TextCaps (use TextVQA as fallback)
# Get comprehensive results in ~40 minutes
```

### For Maximum Compatibility
```python
# Download COCO and POPE manually (always works)
# Use alternative datasets for VizWiz/TextCaps
# Or create custom challenging image set
```

---

## Need Help?

1. **Check official sources:**
   - COCO: https://cocodataset.org
   - POPE: https://github.com/RUCAIBox/POPE
   - VizWiz: https://vizwiz.org
   - TextCaps: https://textvqa.org/textcaps

2. **Search HuggingFace Hub:**
   - https://huggingface.co/datasets
   - Search for dataset name
   - Check alternatives in "Related Datasets"

3. **Ask the community:**
   - HuggingFace Forums: https://discuss.huggingface.co
   - GitHub Issues on dataset repositories

---

**Last Updated:** November 3, 2025  
**Note:** Dataset availability changes over time. If a primary source fails, try alternatives from this guide.
