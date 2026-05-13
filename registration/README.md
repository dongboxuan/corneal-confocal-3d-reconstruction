# Registration Pipeline

This folder contains the reconstruction-oriented image-stack registration
workflow.

Main entry:

```bash
python registration/run_dynamic_windowed_vxm_pipeline.py \
  --image-dir path/to/input_sequence \
  --output-root outputs/example_sequence \
  --model-path models/best_model.pt \
  --preprocess-method sift \
  --coarse-canvas-mode expanded \
  --dynamic-window-mode center_out \
  --target-window-size 25 \
  --min-window-size 10 \
  --max-window-size 40 \
  --roi-selection-mode content_optimal \
  --roi-coverage-split-threshold 0.4
```

The pipeline performs:

1. SIFT-based coarse registration with phase-correlation fallback.
2. Middle-frame anchored transform accumulation.
3. Expanded-canvas placement to preserve content outside the original field of
   view.
4. Dynamic window partitioning.
5. Per-window 512 x 512 ROI selection.
6. ROI coverage check and optional window splitting.
7. Window-level VoxelMorph refinement.
8. Output of both ROI-space and expanded-canvas registered sequences.

`run_dynamic_window_partition_test.py` can be used independently to inspect
coarse-registration jumps and dynamic windows before VoxelMorph inference.
