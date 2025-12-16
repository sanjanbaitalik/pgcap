# Grad-CAM Fix Instructions

## What Changed

I've made several improvements to the Grad-CAM implementation in `pgcap_framework_instructblip.py`:

### Key Changes:

1. **Removed premature normalization** - No longer trying to convert pixel values from [-1,1] to [0,1] before processing
2. **Better gradient handling** - Using `torch.enable_grad()` context and creating explicit gradient-enabled copies
3. **Safer tensor operations** - Detaching gradients before CAM computation
4. **Better error logging** - Now shows detailed error type and traceback
5. **Cleanup** - Properly removing hooks and clearing gradients

## Testing Steps

### In Google Colab:

1. **Re-upload the updated file:**
   - Run Cell 7 (file upload cell)
   - Upload the new `pgcap_framework_instructblip.py`

2. **Restart the runtime:**
   - Go to: `Runtime` → `Restart runtime`
   - This clears the cached module

3. **Re-run the setup cells:**
   ```
   Cell 3:  Install dependencies
   Cell 4:  NLTK data
   Cell 7:  Upload files
   Cell 8:  Verify files
   Cell 11: Load model
   Cell 14: Initialize PGCap
   Cell 15: Test with sample image
   ```

## Expected Outcomes

### Best Case (Grad-CAM Works):
```
Loading sample image...
✓ Image loaded
   Size: (4272, 2848)

Generating caption with PGCap...

======================================================================
RESULTS
======================================================================

Initial Caption: The image features a striped cat...
Rewritten Caption: The image features a striped cat...

Hallucination mask: [0, 0, 1, 0, ...]  ← Real detections!
Groundedness scores: [0.42, 0.67, 0.23, ...]  ← Actual scores!

✓ Test successful!
```

### If Still Failing (But Better Error Info):
```
Generating caption with PGCap...
⚠️ Grad-CAM failed: TypeError: ...
   Grad-CAM computation error: ValueError: ...
   Traceback: ... (first 200 chars)
   Falling back to uniform scores
```

The new error message will show **exactly** where and why it's failing, which will help us debug further.

## Alternative: Disable Grad-CAM Temporarily

If you want to proceed without Grad-CAM for now, modify Cell 15:

```python
# Generate caption WITHOUT Grad-CAM (faster, always works)
result = pgcap(
    image=image,
    prompt="Describe this image in detail.",
    use_gradcam=False,  # ← Changed to False
    return_intermediate=True
)
```

This will use uniform groundedness scores (0.5 for all words), which means:
- ✅ Caption generation still works
- ✅ Can proceed with evaluation
- ✅ Can train the LoRA re-writer
- ⚠️ Won't detect hallucinations (all words treated equally)

## What The Error Might Be

The "PIL image conversion" error suggests that somewhere in InstructBLIP's internals, there's code trying to convert tensors to images for visualization or logging. Possible causes:

1. **Model logging** - Some InstructBLIP versions log attention visualizations
2. **Debug mode** - Model might have debug flags enabled
3. **Processor internals** - Image preprocessor might validate inputs

The updated code should isolate this better with the new error handling.

## Next Steps

After testing, let me know:
1. Does it work now? (See actual groundedness scores)
2. If not, what's the **new detailed error message**?
3. We can then either:
   - Fix the specific issue identified
   - Use a simplified Grad-CAM approach
   - Proceed without Grad-CAM for now

The framework is fully functional even without Grad-CAM - you can still train and evaluate!
