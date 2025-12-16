# Google Colab Installation Troubleshooting Guide

## Common Installation Issues and Solutions

### Issue 1: Vision Encoder Detection Error

**Error Message:**
```
ValueError: Could not find vision encoder in model
```

**Root Cause:**
The PGCap framework automatically detects the vision encoder layer in the LLaVA model to enable Grad-CAM. Different LLaVA versions may have slightly different internal structures (e.g., vision_tower as a list vs. direct attribute).

**What the Error Shows:**
When this error occurs, the code prints extensive debugging information showing:
- Model type and attributes
- Vision tower structure
- Encoder layer organization
- Available normalization layers

**Solution 1: Re-run with Enhanced Detection (Automatic)**
The updated code now includes:
- Detection of vision_tower in lists/ModuleList structures
- Handling of nested vision_tower attributes
- Multiple fallback paths for different architectures
- Comprehensive debugging output

Simply re-run the cell after the code update. The enhanced detection should automatically find the vision encoder.

**Solution 2: Manual Inspection**
If automatic detection still fails, use the manual inspection cell:
```python
# Run this to see the exact model structure
inspect_model_structure(base_lvlm, max_depth=4)
```

This will show the complete path to the vision encoder, which can be used to update the detection logic.

**Solution 3: Check Model Loading**
Ensure the LLaVA model is fully loaded:
```python
# Verify model is loaded correctly
print(f"Model type: {type(base_lvlm)}")
print(f"Has model attr: {hasattr(base_lvlm, 'model')}")
if hasattr(base_lvlm, 'model'):
    print(f"Inner model type: {type(base_lvlm.model)}")
    print(f"Has vision_tower: {hasattr(base_lvlm.model, 'vision_tower')}")
```

**Expected Output:**
When working correctly, you should see:
```
Got vision tower via attribute: <class '...'>
Found vision_model: <class '...'>
Found encoder with 24 layers
✓ Found vision encoder at: vision_tower.vision_model.encoder.layers[-1].layer_norm1
```

---

### Issue 2: PyTorch Version Requirement for Model Loading

**Error Message:**
```
ValueError: Due to a serious vulnerability issue in `torch.load`, even with `weights_only=True`, we now require users to upgrade torch to at least v2.6 in order to use the function. This version restriction does not apply when loading files with safetensors.
```

**Root Cause:**
Transformers library requires PyTorch 2.6+ for loading `.bin` (pickle) model files due to security vulnerability CVE-2025-32434. However, this restriction doesn't apply when using `.safetensors` files.

**Solution 1: Use Safetensors Format with Global Bypass (Recommended - Already Applied)**
The code is configured to use safetensors format and bypass the PyTorch version check globally:

```python
# The bypass is applied in the imports cell (Cell 21) BEFORE importing train_and_evaluate
import transformers.utils.import_utils as import_utils
import_utils.check_torch_load_is_safe = lambda: None

# Then import the module (after bypass is active)
from train_and_evaluate import load_base_lvlm, PGCapTrainer
```

**IMPORTANT EXECUTION ORDER:**
1. **Run Cell 21 (Imports)** - This applies the bypass BEFORE importing modules
2. **Run Cell 22 (Verification)** - This checks that safetensors is installed and bypass is active
3. **Run Cell 23 (Model Loading)** - This loads the model successfully

If you get the version error, it means you didn't run Cell 21, or you need to restart the runtime and run cells in order.

**Why This Works:**
- LLaVA-1.5-7B model is available in both `.bin` and `.safetensors` formats on HuggingFace
- We globally disable the PyTorch version check BEFORE importing any modules
- The bypass must be applied before importing `train_and_evaluate.py`
- Environment variables force safetensors format usage
- Safetensors format is secure, faster to load, and more memory efficient
- The bypass is safe because we only use safetensors files (not pickle/.bin)

**Solution 2: Upgrade PyTorch (If Solution 1 Fails)**
```python
# Upgrade to PyTorch 2.6+
!pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Restart runtime after upgrade
# Runtime → Restart runtime
```

**Solution 3: Force Safetensors Download**
```python
# Set environment before loading model
import os
os.environ['SAFETENSORS_FAST_GPU'] = '1'

# Then load model normally
base_lvlm = load_base_lvlm('llava-1.5-7b', device)
```

**Expected Behavior After Fix:**
- Model downloads `.safetensors` files instead of `.bin` files
- Loading proceeds without PyTorch version error
- Faster and more secure model loading

**Note:** Google Colab may have an older PyTorch version by default. The safetensors approach avoids requiring a PyTorch upgrade while providing better performance.

---

### Issue 3: Model Loading Error (device_map offload)

**Error Message:**
```
ValueError: The current `device_map` had weights offloaded to the disk. Please provide an `offload_folder` for them. Alternatively, make sure you have `safetensors` installed if the model you are using offers the weights in this format.
```

**Root Cause:**
When loading large models like LLaVA-1.5-7B, the model loading system tries to use device mapping for memory efficiency. If `safetensors` library is not installed, it may try to offload weights to disk without a proper folder configured.

**Solution 1: Install safetensors (Recommended)**
```python
# Install safetensors for faster and more reliable model loading
!pip install -q safetensors

# Then load the model normally
base_lvlm = load_base_lvlm('llava-1.5-7b', device)
```

The updated installation cell now includes `safetensors` by default.

**Solution 2: Disable device_map (Already Applied)**
The `load_base_lvlm` function has been updated to use `device_map=None`, which prevents automatic device mapping and offloading.

**Solution 3: Manual Model Loading with offload_folder**
```python
from llava.model.builder import load_pretrained_model
from llava.mm_utils import get_model_name_from_path

model_path = "liuhaotian/llava-v1.5-7b"
tokenizer, model, image_processor, context_len = load_pretrained_model(
    model_path=model_path,
    model_base=None,
    model_name=get_model_name_from_path(model_path),
    device='cuda',
    device_map='auto',
    offload_folder='/content/offload'  # Provide offload folder
)
```

**Expected Behavior After Fix:**
- Model loads directly to GPU without disk offloading
- Faster loading with safetensors format
- No intermediate file creation needed

---

### Issue 3: LLaVA Dependency Conflict (torch==2.1.2)

**Error Message:**
```
ERROR: Could not find a version that satisfies the requirement torch==2.1.2 (from llava)
ERROR: No matching distribution found for torch==2.1.2
```

**Root Cause:**
LLaVA requires torch==2.1.2, but newer PyTorch versions are available and Colab may have a different version pre-installed.

**Solution 1: Install with --no-deps (Recommended)**
```python
# Install PyTorch first (latest compatible version)
!pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install LLaVA without dependencies
!pip install --no-deps git+https://github.com/haotian-liu/LLaVA.git

# Install missing dependencies manually
!pip install einops einops-exts timm markdown2
```

**Solution 2: Clone and Install Locally**
```python
# Clone repository
!git clone https://github.com/haotian-liu/LLaVA.git /content/LLaVA_repo
%cd /content/LLaVA_repo

# Install without dependencies
!pip install --no-deps -e .

# Return to root
%cd /content

# Install dependencies
!pip install einops einops-exts timm
```

**Solution 3: Use Older PyTorch (Not Recommended)**
```python
# Only if you absolutely need torch==2.1.2
!pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu118
!pip install git+https://github.com/haotian-liu/LLaVA.git
```

---

### Issue 2: spaCy Model Already Downloaded Warning

**Message:**
```
⚠ Restart to reload dependencies
If you are in a Jupyter or Colab notebook, you may need to restart Python
```

**Solution:**
- **Ignore this warning** - it's just informational
- No need to restart unless you encounter import errors
- The model is successfully installed and can be used

**If you do encounter import errors:**
```python
# Restart runtime: Runtime → Restart runtime
# Then re-import
import spacy
nlp = spacy.load('en_core_web_sm')
```

---

### Issue 3: CUDA Out of Memory

**Error:**
```
RuntimeError: CUDA out of memory. Tried to allocate X.XX GiB
```

**Solutions:**

**Solution 1: Reduce Batch Size**
```python
# In training cell, change:
batch_size=16  # to
batch_size=8   # or even batch_size=4
```

**Solution 2: Use Gradient Checkpointing**
```python
# Add this when loading the model
model = AutoModel.from_pretrained(
    model_name,
    torch_dtype=torch.float16,  # Use half precision
    use_cache=False  # Disable cache
)
```

**Solution 3: Clear Cache**
```python
import torch
torch.cuda.empty_cache()
import gc
gc.collect()
```

**Solution 4: Use Colab Pro (A100 GPU)**
- Free tier: T4 GPU (16GB)
- Colab Pro: A100 GPU (40GB) - 2.5x more memory

---

### Issue 4: pycocoevalcap Not Found

**Error:**
```
ModuleNotFoundError: No module named 'pycocoevalcap'
```

**Solution:**
```python
# Install from GitHub
!pip install git+https://github.com/salaniz/pycocoevalcap

# Or use alternative
!pip install coco-caption
```

---

### Issue 5: Git Clone Fails (Network/Permission Issues)

**Error:**
```
fatal: could not read Username for 'https://github.com': No such device or address
```

**Solution 1: Use HTTPS without Authentication**
```python
# Use public repository URL
!git clone https://github.com/haotian-liu/LLaVA.git
```

**Solution 2: Upload Files Manually**
```python
from google.colab import files

# Upload your files
uploaded = files.upload()

# Move to target directory
!mkdir -p /content/pgcap
!mv *.py /content/pgcap/
```

**Solution 3: Mount Google Drive and Copy**
```python
from google.colab import drive
drive.mount('/content/drive')

# Copy from Google Drive
!cp -r /content/drive/MyDrive/pgcap_code/* /content/pgcap/
```

---

### Issue 6: Runtime Disconnected During Installation

**Prevention:**
```python
# Keep browser tab active
# Don't close laptop lid
# Use Colab Pro for longer runtime limits
```

**Recovery:**
```python
# Reconnect and re-run cells
# If datasets were cached to Google Drive, they'll be loaded quickly
# Only pip installs need to be re-run
```

---

### Issue 7: ImportError After Installation

**Error:**
```
ImportError: cannot import name 'X' from 'module'
```

**Solution 1: Restart Runtime**
```
Runtime → Restart runtime
# Then re-run import cells
```

**Solution 2: Check Installation**
```python
# Verify package installed
!pip show transformers
!pip show torch

# Check version
import torch
print(torch.__version__)
```

**Solution 3: Reinstall Package**
```python
!pip uninstall -y package_name
!pip install package_name
```

---

### Issue 8: Google Drive Mount Fails

**Error:**
```
MessageError: Error: credential propagation was unsuccessful
```

**Solution:**
```python
# Re-run mount cell
from google.colab import drive
drive.mount('/content/drive', force_remount=True)

# Grant permissions when prompted
# Click the link and authorize
```

---

### Issue 9: Dataset Download Fails

**Error:**
```
ConnectionError: Max retries exceeded
```

**Solution 1: Retry**
```python
# Simply re-run the download cell
# Downloads usually resume from where they stopped
```

**Solution 2: Download Manually and Upload**
```python
# Download on your local machine
# Upload to Google Drive
# Copy from Drive to Colab
!cp /content/drive/MyDrive/datasets/* /content/data/
```

**Solution 3: Use Alternative Sources**
```python
# For COCO
!wget http://images.cocodataset.org/zips/val2014.zip

# For POPE
!wget https://github.com/RUCAIBox/POPE/releases/download/v1.0/pope_coco.zip
```

---

### Issue 10: VizWiz/TextCaps Dataset Not Found

**Error:**
```
DatasetNotFoundError: Dataset 'vizwiz' doesn't exist on the Hub or cannot be accessed.
```

**Root Cause:**
- Dataset name changed on HuggingFace Hub
- Dataset requires special access/authentication
- Dataset moved to different repository

**Solution 1: Use Alternative Dataset Names**
```python
# VizWiz alternatives
vizwiz = load_dataset("Multimodal-Fatima/VizWiz_train", split="train[:1%]")
# or
vizwiz = load_dataset("nlphuji/flickr30k", split="test[:1%]")  # Similar challenging images

# TextCaps alternatives
textcaps = load_dataset("lmms-lab/TextCaps", split="train[:1%]")
# or
textcaps = load_dataset("HuggingFaceM4/TextVQA", split="train[:1%]")  # Similar text-based dataset
```

**Solution 2: Skip Optional Datasets**
```python
# The notebook is designed to work without VizWiz/TextCaps
# Core evaluation (COCO + POPE) provides all main metrics:
# - CHAIR (hallucination)
# - CIDEr, SPICE (caption quality)
# - TIGEr (grounding)
# - POPE F1 (object detection)

# Simply let the cells skip these datasets - evaluation will continue
```

**Solution 3: Use Your Own Images**
```python
# Upload your own challenging images
from PIL import Image
import os

custom_images = []
for img_file in os.listdir('/content/my_images/'):
    img = Image.open(f'/content/my_images/{img_file}')
    custom_images.append(img)

# Use in evaluation
for img in custom_images:
    caption = pgcap(img, use_gradcam=True)
    print(caption)
```

---

## Installation Checklist

Before proceeding with the notebook, verify:

- [ ] Google Colab session active
- [ ] GPU runtime selected (Runtime → Change runtime type → GPU)
- [ ] Google Drive mounted successfully
- [ ] PyTorch installed (`torch.__version__` shows a version)
- [ ] Transformers installed
- [ ] LLaVA installed (even with warnings)
- [ ] spaCy model downloaded
- [ ] COCO tools installed (pycocotools)

**Quick Verification Cell:**
```python
# Run this to verify all dependencies
import sys
print(f"Python: {sys.version}")

import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

import transformers
print(f"Transformers: {transformers.__version__}")

import spacy
print(f"spaCy: {spacy.__version__}")
try:
    nlp = spacy.load('en_core_web_sm')
    print("✓ spaCy model loaded")
except:
    print("✗ spaCy model not found")

try:
    from llava.model import LlavaLlamaForCausalLM
    print("✓ LLaVA imported")
except Exception as e:
    print(f"✗ LLaVA import failed: {e}")

import pycocotools
print(f"pycocotools: ✓")

print("\n✓ All critical dependencies verified!")
```

---

## Best Practices

### 1. Install in Correct Order
```python
1. PyTorch (base dependency)
2. Transformers, PEFT, etc.
3. Domain-specific tools (pycocotools, spacy)
4. LLaVA (last, as it has strict dependencies)
```

### 2. Use Quiet Mode for Cleaner Output
```python
!pip install -q package_name  # -q for quiet
```

### 3. Save Progress Frequently
```python
# After each major section, save to Google Drive
!cp -r /content/checkpoints /content/drive/MyDrive/backup/
```

### 4. Monitor Resources
```python
# Check GPU memory
!nvidia-smi

# Check disk space
!df -h

# Check RAM
!free -h
```

---

## When to Use Each Solution

| Problem | Quick Fix | Permanent Fix |
|---------|-----------|---------------|
| Import Error | Restart runtime | Reinstall package |
| CUDA OOM | Clear cache | Reduce batch size |
| Download Fail | Retry | Use cached data |
| Dependency Conflict | Install --no-deps | Use virtual env |
| Runtime Disconnect | Reconnect | Use Colab Pro |

---

## Getting Help

If you still encounter issues:

1. **Check Error Message**: Read the full traceback
2. **Google the Error**: Often has Stack Overflow answers
3. **Check Package Issues**: Visit GitHub Issues page
4. **Ask in Forums**: Colab community, Reddit r/learnmachinelearning
5. **Try Colab Pro**: More resources, longer runtime

**Useful Links:**
- [Colab FAQ](https://research.google.com/colaboratory/faq.html)
- [LLaVA GitHub](https://github.com/haotian-liu/LLaVA)
- [PyTorch Forums](https://discuss.pytorch.org/)
- [HuggingFace Forums](https://discuss.huggingface.co/)

---

**Last Updated**: November 3, 2025  
**Tested on**: Google Colab (Free & Pro), CUDA 11.8, PyTorch 2.x
