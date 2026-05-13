# Registration Workflow Notes

The registration workflow is designed for through-focus corneal confocal image
stacks. Its goal is not to win a standalone two-frame registration benchmark,
but to preserve global stack geometry while reducing local inter-frame mismatch
enough for volumetric visualization.

The fixed workflow has the following stages.

1. Read the input sequence, convert images to grayscale, normalize intensity,
   and resize to the 512 x 512 model input size when needed.
2. Estimate adjacent-frame coarse transforms using SIFT-based similarity
   registration. The accepted scale range is constrained to 0.75-1.25 and the
   rotation threshold is constrained in the pipeline. If SIFT is unstable or
   produces an invalid transform, the pipeline falls back to translation-only
   phase correlation.
3. Use the middle frame as the global anchor. Adjacent transforms are
   accumulated from the anchor toward both sequence ends.
4. Build an expanded global canvas from the union of transformed frame
   bounding boxes. This preserves image content that would otherwise leave the
   original 512 x 512 field of view.
5. Partition the sequence into dynamic windows. The default center-out strategy
   starts from the anchor region and splits outward. The target window length is
   about 25 frames, with an allowed range of 10-40 frames.
6. For each window, choose a 512 x 512 ROI from the expanded canvas. The default
   `content_optimal` mode maximizes the amount of valid nonzero content from
   all frames in the window.
7. Check ROI content coverage. If the minimum per-frame fraction inside the ROI
   is below 0.4, the window is recursively split near low-coverage or high-jump
   edges, and each subwindow gets its own ROI.
8. Run VoxelMorph refinement independently inside each dynamic window.
9. Save both the local 512 x 512 registered ROI sequence and the expanded-canvas
   sequence with refined ROIs pasted back into their global positions.

The most important design decision is the separation between global placement
and local refinement. Coarse registration establishes the stack-level spatial
layout, while VoxelMorph is used only inside short windows to reduce residual
local mismatch.

Important outputs:

- `dynamic_partition/dynamic_partition_summary.json`: window boundaries,
  coarse-registration scores, ROI coverage records, and parameters.
- `dynamic_partition/edge_scores.png`: diagnostic plot for coarse-motion jumps.
- `window_runs/`: per-window VoxelMorph inputs, outputs, and diagnostics.
- `final_sequence/registered_images/`: 512 x 512 ROI-space registered sequence.
- `final_sequence_expanded/registered_images/`: expanded-canvas registered
  sequence for volumetric reconstruction.
- `pipeline_summary.json`: final run summary and output paths.
