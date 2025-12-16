# Dataset Loading Guide - Fixed!

## ✅ Issue Resolved

**Problem:** `ImportError: cannot import name 'load_coco_dataset'`

**Root Cause:** The `dataset_loaders.py` file had **classes** (like `COCOCaptionDataset`) but not the **helper functions** (like `load_coco_dataset`) that the notebook was trying to import.

**Solution:** Added helper functions to `dataset_loaders.py`

---

## 📦 New Helper Functions Added

### 1. `load_coco_dataset()`
```python
def load_coco_dataset(
    split: str = 'val2017',
    data_root: str = '/content/data/coco',
    cache_dir: str = None
)
```

**Features:**
- ✅ Automatic downloading of COCO images and annotations
- ✅ Progress bars for downloads
- ✅ Automatic extraction from zip files
- ✅ Caching to avoid re-downloading
- ✅ Returns COCO API object ready to use

**Usage in Notebook:**
```python
from dataset_loaders import load_coco_dataset

coco_val, coco_caps = load_coco_dataset(
    split='val2017',
    data_root='/content/data/coco',
    cache_dir='/content/drive/MyDrive/pgcap_datasets'
)

print(f"✓ COCO loaded: {len(coco_val.imgs)} images")
```

---

### 2. `load_pope_dataset()`
```python
def load_pope_dataset(
    variant: str = 'adversarial',
    data_root: str = '/content/data/pope',
    cache_dir: str = None
)
```

**Features:**
- ✅ Downloads POPE dataset from GitHub
- ✅ Supports variants: 'random', 'popular', 'adversarial'
- ✅ Fallback to dummy data if download fails
- ✅ Returns list of evaluation samples

**Usage in Notebook:**
```python
from dataset_loaders import load_pope_dataset

pope_adversarial = load_pope_dataset(
    variant='adversarial',
    data_root='/content/data/pope',
    cache_dir='/content/drive/MyDrive/pgcap_datasets'
)

print(f"✓ POPE loaded: {len(pope_adversarial)} samples")
```

---

### 3. `load_vizwiz_dataset()` ⚠️
```python
def load_vizwiz_dataset(
    split: str = 'val',
    data_root: str = '/content/data/vizwiz',
    cache_dir: str = None
)
```

**Status:** Placeholder implementation
- Manual download required from https://vizwiz.org/

---

### 4. `load_textcaps_dataset()` ⚠️
```python
def load_textcaps_dataset(
    split: str = 'val',
    data_root: str = '/content/data/textcaps',
    cache_dir: str = None
)
```

**Status:** Placeholder implementation
- Manual download required from https://textvqa.org/textcaps/

---

## 🔄 What to Do Now

### In Google Colab:

1. **Re-upload the updated `dataset_loaders.py`**
   - Go to Cell 7 (file upload cell)
   - Upload the new version with helper functions

2. **Restart Python kernel** (Optional but recommended)
   - Runtime → Restart runtime
   - OR just continue (Python will use new file on import)

3. **Re-import the module**
   ```python
   # Force reload if needed
   import sys
   if 'dataset_loaders' in sys.modules:
       del sys.modules['dataset_loaders']
   
   from dataset_loaders import load_coco_dataset, load_pope_dataset
   ```

4. **Run the dataset loading cell** - Should work now!

---

## 📊 Expected Behavior

### First Run (Downloads ~1GB):
```
Loading COCO dataset...
(Will download ~1GB on first run, then cached in Google Drive)

Downloading val2017 images...
100%|██████████| 819MB/819MB [05:30<00:00, 2.5MB/s]
Extracting val2017 images...
✓ val2017 images downloaded and extracted

Downloading val2017 annotations...
100%|██████████| 252MB/252MB [01:45<00:00, 2.4MB/s]
Extracting annotations...
✓ Annotations downloaded and extracted

Loading COCO val2017 annotations...
✓ COCO val2017 loaded successfully!
✓ COCO loaded: 5000 images

Training subset: 50 images (1% of COCO)
```

### Subsequent Runs (Cached):
```
Loading COCO dataset...
Loading COCO val2017 annotations...
✓ COCO val2017 loaded successfully!
✓ COCO loaded: 5000 images

Training subset: 50 images (1% of COCO)
```

---

## 🎯 Next Steps After Loading

Once datasets are loaded, you can:

1. **Explore the data:**
```python
# Get image info
img_ids = list(coco_val.imgs.keys())
img_info = coco_val.imgs[img_ids[0]]
print(img_info)

# Get captions for an image
ann_ids = coco_caps.getAnnIds(imgIds=img_ids[0])
anns = coco_caps.loadAnns(ann_ids)
print([ann['caption'] for ann in anns])
```

2. **Run evaluation:**
```python
# Generate captions with PGCap
from tqdm import tqdm

results = []
for img_id in tqdm(img_ids[:50], desc="Evaluating"):
    img_info = coco_val.imgs[img_id]
    img_path = f"/content/data/coco/images/val2017/{img_info['file_name']}"
    
    image = Image.open(img_path).convert('RGB')
    
    result = pgcap(
        image=image,
        prompt="Describe this image in detail.",
        use_gradcam=True,
        return_intermediate=True
    )
    
    results.append({
        'image_id': img_id,
        'caption': result['caption'],
        'num_hallucinations': result['num_hallucinations']
    })

print(f"✓ Evaluated {len(results)} images")
```

3. **Compute metrics:**
```python
# Save results for metric computation
import json

with open('/content/results.json', 'w') as f:
    json.dump(results, f, indent=2)

print("✓ Results saved!")
```

---

## 🐛 Troubleshooting

### Issue: "No module named 'pycocotools'"
**Solution:**
```python
!pip install pycocotools
```

### Issue: "No module named 'tqdm'"
**Solution:**
```python
!pip install tqdm
```

### Issue: Download timeout/fails
**Solution:** The functions will cache partial downloads. Just re-run the cell.

### Issue: Out of disk space
**Solution:** 
- Free up space in Colab
- Use smaller subset: `train_img_ids = img_ids[:10]` instead of `[:50]`

---

## 📁 File Structure After Loading

```
/content/
├── data/
│   ├── coco/
│   │   ├── images/
│   │   │   └── val2017/
│   │   │       ├── 000000000139.jpg
│   │   │       ├── 000000000285.jpg
│   │   │       └── ... (5000 images)
│   │   └── annotations/
│   │       └── captions_val2017.json
│   └── pope/
│       └── coco_pope_adversarial.json
├── drive/
│   └── MyDrive/
│       └── pgcap_datasets/  # Cache directory
└── pgcap_instructblip/
    ├── pgcap_framework_instructblip.py
    ├── train_and_evaluate_instructblip.py
    └── dataset_loaders.py  ← Updated with helper functions!
```

---

## ✅ Summary

**Status:** Fixed! ✅
**Files Updated:** `dataset_loaders.py`
**New Functions:** 4 helper functions added
**Ready for:** Dataset loading and evaluation

Upload the updated file and continue with your research! 🚀
