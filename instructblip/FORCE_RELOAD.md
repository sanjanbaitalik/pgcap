# Quick Fix for Colab - Force Reload Module

Run this cell in Colab to force reload the dataset_loaders module:

```python
# Force reload the module
import sys

# Remove from cache if present
if 'dataset_loaders' in sys.modules:
    del sys.modules['dataset_loaders']
    print("✓ Removed old dataset_loaders from cache")

# Now import fresh
from dataset_loaders import load_coco_dataset, load_pope_dataset

print("✓ Successfully imported load_coco_dataset and load_pope_dataset")
print()

# Test that they're callable
print(f"load_coco_dataset: {callable(load_coco_dataset)}")
print(f"load_pope_dataset: {callable(load_pope_dataset)}")
```

If you still get the error, it means the file wasn't actually uploaded. Make sure to:

1. Go to Cell 7 (file upload cell)
2. Re-run it
3. Upload the NEW dataset_loaders.py (the one with the functions added)
4. Then run the cell above to force reload
