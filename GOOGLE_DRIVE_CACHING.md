# Google Drive Dataset Caching Guide

## Overview

The PGCap Colab notebook now includes **automatic dataset caching** to Google Drive. This means:

1. **First run**: Downloads all datasets and saves to Google Drive
2. **Subsequent runs**: Loads datasets from Google Drive cache (much faster!)
3. **No manual intervention**: Everything happens automatically

## How It Works

### First Run (With Downloads)
```
1. Mount Google Drive
2. Check for existing datasets in /MyDrive/pgcap_datasets/
3. Not found → Download all datasets
4. Save to /content/data/
5. Copy to Google Drive: /MyDrive/pgcap_datasets/
6. Continue with training/evaluation
```

**Time**: ~15 minutes for dataset downloads + copying

### Subsequent Runs (From Cache)
```
1. Mount Google Drive
2. Check for existing datasets in /MyDrive/pgcap_datasets/
3. Found! → Create symlink to cached datasets
4. Skip downloads entirely
5. Continue with training/evaluation
```

**Time**: ~1 minute to verify and link

## Storage Structure in Google Drive

After first run, your Google Drive will have:

```
MyDrive/
├── pgcap_datasets/              # ~755 MB (cached datasets)
│   ├── coco/
│   │   ├── images/              # 50 images (~100 MB)
│   │   └── annotations/         # JSON files (~500 MB)
│   ├── pope/                    # 3 JSON files (~5 MB)
│   ├── vizwiz/                  # HuggingFace dataset (~50 MB)
│   └── textcaps/                # HuggingFace dataset (~100 MB)
│
└── pgcap_results/               # Generated after evaluation
    ├── checkpoints/             # Trained model (~200 MB)
    └── outputs/                 # Results, figures (~50 MB)
```

**Total Google Drive Usage**: ~1 GB

## Benefits

### 🚀 Speed Improvements
| Phase | First Run | Cached Run | Time Saved |
|-------|-----------|------------|------------|
| Dataset Download | 15 min | 1 min | 14 min |
| COCO Images | 10 min | 0 min | 10 min |
| Annotations | 3 min | 0 min | 3 min |
| POPE/VizWiz/TextCaps | 2 min | 0 min | 2 min |
| **Total** | **~15 min** | **~1 min** | **~14 min** |

### 💾 Storage Efficiency
- **Reusable**: Share datasets across multiple notebook runs
- **Persistent**: Datasets remain even if Colab runtime disconnects
- **Space-efficient**: Only ~755 MB for all datasets (1% scale)

### 🔄 Reliability
- **No re-downloads**: Avoid rate limits and network issues
- **Consistent data**: Same dataset across all runs
- **Resume-friendly**: If Colab crashes during training, datasets are still available

## What Gets Cached

✅ **Cached (saved to Google Drive)**:
- COCO validation images (50 images)
- COCO annotations (instances, captions)
- POPE datasets (adversarial, popular, random)
- VizWiz validation set (1%)
- TextCaps validation set (1%)

❌ **Not cached (downloaded fresh)**:
- Python packages (pip install)
- Model weights (HuggingFace cache)
- LLaVA code repository

## Manual Management

### Check Cache Status
```python
import os
cache_path = '/content/drive/MyDrive/pgcap_datasets'
if os.path.exists(cache_path):
    print("✓ Cache exists")
    # Check sizes
    !du -sh /content/drive/MyDrive/pgcap_datasets/*
else:
    print("✗ No cache found")
```

### Clear Cache (if needed)
```python
# Only do this if you want to re-download datasets
!rm -rf /content/drive/MyDrive/pgcap_datasets
print("Cache cleared. Datasets will be re-downloaded on next run.")
```

### Force Re-download
If you want to force a fresh download:
1. Delete the Google Drive folder: `/MyDrive/pgcap_datasets/`
2. Re-run the notebook
3. Datasets will be downloaded and cached again

## Troubleshooting

### Issue: "Permission denied" when accessing Google Drive
**Solution**: 
1. Re-mount Google Drive: Run the mount cell again
2. Grant permissions when prompted
3. Verify access: `!ls /content/drive/MyDrive/`

### Issue: "Datasets not found" even though cache exists
**Solution**:
```python
# Verify path
!ls -la /content/drive/MyDrive/pgcap_datasets/

# If exists but not linked, manually create symlink
!ln -s /content/drive/MyDrive/pgcap_datasets /content/data
```

### Issue: "Out of Google Drive storage"
**Solution**:
- Google Drive free tier: 15 GB
- PGCap needs: ~1 GB total
- If full, clear other files or upgrade to Google One
- Check usage: https://drive.google.com/settings/storage

### Issue: Slow Google Drive access
**Solution**:
- Google Drive I/O can be slower than local disk
- For fastest performance, use Colab Pro with more RAM
- Alternative: Accept slight slowdown for convenience of caching

## Best Practices

### ✅ Recommended Workflow
1. **First run**: Let notebook download and cache datasets (~15 min)
2. **Subsequent runs**: Enjoy fast startup from cache (~1 min)
3. **Experimentation**: Modify code without worrying about re-downloads
4. **Sharing**: Share Google Drive folder link with collaborators

### ⚠️ Things to Avoid
- Don't delete cache unless you want to re-download
- Don't modify cached datasets (read-only is safest)
- Don't run multiple notebooks simultaneously accessing same cache (may cause conflicts)

## FAQ

**Q: Can I use this with Colab Pro?**  
A: Yes! Works identically on free and Pro tiers. Pro gives faster overall execution.

**Q: What if I want to use 10% or 100% of datasets?**  
A: Increase the percentage in download cells. Cache will grow proportionally:
- 1% (current): ~755 MB
- 10%: ~7.5 GB
- 100%: ~75 GB (requires Google One subscription)

**Q: Can I share the cache with collaborators?**  
A: Yes! Share the `/MyDrive/pgcap_datasets/` folder via Google Drive sharing.

**Q: Does this work with other datasets?**  
A: Yes! Same pattern applies. Just add your dataset download to the caching logic.

**Q: What about model checkpoints?**  
A: Checkpoints are saved separately to `/MyDrive/pgcap_results/checkpoints/`

## Summary

The Google Drive caching system makes the PGCap notebook:
- ⚡ **14 minutes faster** on subsequent runs
- 💾 **More reliable** (no network dependency after first run)
- 🔄 **More convenient** (automatic, no manual steps)
- 💰 **Cost-effective** (uses only ~1 GB of free Google Drive)

Just run the notebook once, and all future runs will be much faster! 🚀

---

**Last Updated**: November 3, 2025  
**Compatible with**: Google Colab (Free & Pro), Google Drive (Free & One)
