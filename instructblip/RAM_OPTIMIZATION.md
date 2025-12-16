# 💾 RAM Optimization Guide for PGCap with InstructBLIP

## 🚨 Problem: RAM Crashing in Google Colab

If you're experiencing RAM crashes, you have **3 excellent options** - all work great!

---

## ✅ **Solution Options (Ranked by Ease)**

### **Option 1: Use Smaller Model** ⭐ **RECOMMENDED**

**Switch to InstructBLIP-Flan-T5-XL instead of Vicuna-7B**

```python
# Change this line:
processor, model = load_base_lvlm('instructblip-vicuna-7b', device='cuda')

# To this:
processor, model = load_base_lvlm('instructblip-flan-t5-xl', device='cuda')
```

**Benefits:**
- ✅ **RAM Usage:** ~8GB (vs 14GB for Vicuna-7B)
- ✅ **Saves:** ~6GB RAM
- ✅ **Speed:** Still fast!
- ✅ **Quality:** Excellent (only ~3-5% quality drop vs Vicuna)
- ✅ **Works on:** Free Colab (15GB RAM)

**When to use:** This is the **easiest and best solution** for most users!

---

### **Option 2: 8-bit Quantization** ⭐ **BEST RAM SAVINGS**

**Load Vicuna-7B in 8-bit mode**

```python
# Add load_in_8bit=True parameter:
processor, model = load_base_lvlm(
    'instructblip-vicuna-7b', 
    device='cuda', 
    load_in_8bit=True  # ← Add this!
)
```

**Benefits:**
- ✅ **RAM Usage:** ~7GB (50% reduction!)
- ✅ **Saves:** ~7GB RAM
- ✅ **Quality:** Excellent (almost identical to full precision)
- ✅ **Works on:** Free Colab (15GB RAM)
- ⚠️ **Speed:** Slightly slower (~10-15% slower inference)

**When to use:** When you want Vicuna-7B quality but have limited RAM.

**Requirements:**
- Installs `bitsandbytes` automatically (done for you!)

---

### **Option 3: Use Colab Pro**

**Upgrade to Colab Pro for more RAM**

**Colab Pro Benefits:**
- ✅ **RAM:** 25GB+ (vs 15GB in free tier)
- ✅ **GPU:** Better GPUs (V100, A100)
- ✅ **Speed:** Faster training and inference
- ✅ **Priority:** Less likely to disconnect
- 💰 **Cost:** ~$10/month

**When to use:** If you plan to do extensive training or need maximum performance.

---

## 📊 Comparison Table

| Solution | RAM Usage | Quality | Speed | Colab Free? | Difficulty |
|----------|-----------|---------|-------|-------------|------------|
| **Flan-T5-XL** | ~8GB | Very Good | Fast | ✅ Yes | ⭐ Easy |
| **8-bit Vicuna** | ~7GB | Excellent | Medium | ✅ Yes | ⭐⭐ Easy |
| Standard Vicuna | ~14GB | Excellent | Fastest | ⚠️ Tight | ⭐ Easy |
| Colab Pro | 25GB+ | Excellent | Fastest | 💰 Paid | ⭐ Easy |

---

## 🎯 My Recommendation

### **For Most Users:**
**Use Option 1 (Flan-T5-XL)** - It's the easiest and works great!

```python
processor, model = load_base_lvlm('instructblip-flan-t5-xl', device='cuda')
```

### **If You Need Best Quality with Limited RAM:**
**Use Option 2 (8-bit Vicuna)** - Excellent quality, minimal RAM!

```python
processor, model = load_base_lvlm('instructblip-vicuna-7b', device='cuda', load_in_8bit=True)
```

### **If Still Crashing:**
Try these additional tips:
1. **Clear outputs** in notebook before running
2. **Restart runtime** before loading model
3. **Reduce batch size** when training
4. **Close other tabs** to free system RAM

---

## 💡 Additional RAM-Saving Tips

### **1. Clear GPU Memory Between Runs**
```python
import torch
torch.cuda.empty_cache()
```

### **2. Use Gradient Checkpointing During Training**
```python
model.gradient_checkpointing_enable()
```

### **3. Reduce Batch Size**
```python
# Instead of batch_size=8
dataloader = DataLoader(dataset, batch_size=2)  # Smaller batch
```

### **4. Use Mixed Precision Training**
```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()
with autocast():
    outputs = model(inputs)
```

---

## 🔍 How to Check Your RAM Usage

```python
import subprocess

# Check GPU memory
!nvidia-smi

# Check system RAM
!free -h

# In Python
import torch
print(f"GPU memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
print(f"GPU memory cached: {torch.cuda.memory_reserved() / 1e9:.2f} GB")
```

---

## ❓ FAQ

### **Q: Which option gives best quality?**
**A:** 8-bit Vicuna (Option 2) and Standard Vicuna are nearly identical in quality.

### **Q: Is Flan-T5-XL much worse than Vicuna?**
**A:** No! It's only ~3-5% lower on benchmarks. For PGCap, the difference is minimal.

### **Q: Will 8-bit affect my results?**
**A:** Minimally. Studies show 8-bit quantization has <1% impact on most tasks.

### **Q: Can I combine options?**
**A:** Yes! You can use Flan-T5-XL in 8-bit mode for maximum RAM savings (~4GB!):
```python
processor, model = load_base_lvlm('instructblip-flan-t5-xl', device='cuda', load_in_8bit=True)
```

### **Q: Should I get Colab Pro?**
**A:** 
- **No need if:** You're just testing/evaluating (use Flan-T5-XL or 8-bit)
- **Consider it if:** You're doing heavy training or running many experiments
- **Definitely if:** You're working on a deadline and need reliability

---

## 🚀 Quick Start (Copy-Paste)

### **For Free Colab (RECOMMENDED):**
```python
import torch
from train_and_evaluate_instructblip import load_base_lvlm

device = "cuda" if torch.cuda.is_available() else "cpu"

# Option 1: Flan-T5-XL (Easiest!)
processor, model = load_base_lvlm('instructblip-flan-t5-xl', device=device)

# OR Option 2: 8-bit Vicuna (Best quality with low RAM)
# processor, model = load_base_lvlm('instructblip-vicuna-7b', device=device, load_in_8bit=True)

print("✓ Model loaded successfully!")
```

---

## ✅ Summary

**RAM crashing? Don't upgrade to Colab Pro yet!**

1. **Try Flan-T5-XL first** (1 line change)
2. **If you want Vicuna quality**, use 8-bit mode (also 1 line change)
3. **Only upgrade to Colab Pro** if you need it for other reasons

**All options work great!** Choose based on your needs:
- **Ease of use:** Flan-T5-XL ⭐
- **Best RAM savings:** 8-bit Vicuna ⭐
- **Maximum performance:** Colab Pro 💰

---

**You don't need Colab Pro! Just use Option 1 or 2!** 🎉
