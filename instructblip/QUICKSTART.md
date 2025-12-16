# 🚀 Quick Start Guide: PGCap with InstructBLIP

**Get started in 5 minutes!**

## Step 1: Open Google Colab

1. Go to [colab.research.google.com](https://colab.research.google.com/)
2. Click **File → Upload notebook**
3. Upload `colab_pgcap_instructblip.ipynb` from this directory

## Step 2: Run Setup Cells

Run the first 4 cells in order:

```python
# Cell 1: Check GPU
!nvidia-smi

# Cell 2: Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Cell 3: Install dependencies
!pip install -q torch torchvision transformers accelerate safetensors ...

# Cell 4: Download NLTK data
import nltk
nltk.download('punkt')
```

## Step 3: Upload Python Files

When you reach the upload cell, upload these 3 files:

1. ✅ `pgcap_framework_instructblip.py`
2. ✅ `train_and_evaluate_instructblip.py`
3. ✅ `dataset_loaders.py`

**Where to find them:**
All 3 files are in this `instructblip/` directory!

## Step 4: Load Model (The Easy Part!)

Run the model loading cell:

```python
from train_and_evaluate_instructblip import load_base_lvlm

processor, model = load_base_lvlm('instructblip-vicuna-7b', device='cuda')
```

**That's it!** No PyTorch version hacks, no bypass tricks - just works! ✨

**First run:** Downloads ~13.6GB (5-10 minutes)  
**Subsequent runs:** Uses cache (~30 seconds)

## Step 5: Initialize PGCap

```python
from pgcap_framework_instructblip import PGCapFramework

model.processor = processor

pgcap = PGCapFramework(
    base_lvlm=model,
    groundedness_threshold=0.35,
    device='cuda'
)
```

## Step 6: Test with Sample Image

Run the test cell to verify everything works:

```python
# Loads a cat image from Unsplash
# Generates caption
# Shows results

# You should see:
# ✓ Initial caption
# ✓ Grounded caption (with hallucinations removed)
# ✓ Hallucination mask
```

## 🎉 You're Done!

From here you can:
- Load your own images
- Train on COCO dataset
- Evaluate on POPE
- Run full metrics

---

## 💡 Pro Tips

### Tip 1: Save Everything to Google Drive
```python
checkpoint_dir = '/content/drive/MyDrive/pgcap_checkpoints'
!mkdir -p {checkpoint_dir}
```

### Tip 2: Use Smaller Model if Memory Limited
```python
# Instead of vicuna-7b, use:
processor, model = load_base_lvlm('instructblip-flan-t5-xl', device='cuda')
```

### Tip 3: Enable Auto-Save
Add this at the top of your notebook:
```python
from google.colab import drive
drive.mount('/content/drive')

# Notebook auto-saves to Google Drive
```

---

## ⚠️ Troubleshooting

### "Out of memory" error?
```python
# Reduce batch size
# Or use FP16
model = model.half()
```

### "Module not found" error?
```python
# Verify files uploaded
!ls -lh /content/pgcap_instructblip/

# Should show:
# pgcap_framework_instructblip.py
# train_and_evaluate_instructblip.py
# dataset_loaders.py
```

### Model not downloading?
```python
# Check internet connection
!ping -c 3 huggingface.co

# Or manually specify cache
from transformers import InstructBlipForConditionalGeneration
model = InstructBlipForConditionalGeneration.from_pretrained(
    "Salesforce/instructblip-vicuna-7b",
    cache_dir='/content/drive/MyDrive/model_cache'
)
```

---

## 📊 What to Expect

**Loading times:**
- First run: 5-10 minutes (downloads model)
- Subsequent runs: 30 seconds (uses cache)

**Memory usage:**
- InstructBLIP-Vicuna-7B: ~14GB GPU RAM
- InstructBLIP-Flan-T5-XL: ~8GB GPU RAM
- Colab T4 GPU: 16GB (plenty!)

**Inference speed:**
- ~1-2 seconds per image
- ~30-50 images per minute

---

## 🎯 Next Steps

Once basic setup works:

1. **Load COCO dataset** (Cell 11)
2. **Run evaluation** (Cell 14)
3. **Train LoRA re-writer** (Cell 13)
4. **Compare with baselines** (Cell 15)

---

**Questions?** Check the main [README.md](README.md) for detailed documentation!

**Ready?** Open that notebook and let's go! 🚀
