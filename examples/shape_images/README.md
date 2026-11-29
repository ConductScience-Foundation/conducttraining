# Geometric Shape Image Folder Quickstart

Demonstrates pointing `ctrain start` directly at a plain folder of images without writing a JSONL file first:

1. **SVG Generator (`generate_sample_shapes.py`):** Writes 4 generic geometric SVG images (`circle`, `square`, `triangle`, `empty`) on CPU.
2. **1-Command Image Folder Start (`ctrain start`):** Automatically creates `vision_card` items, infers `group_id` from filename batch prefixes (`batchA`, `batchB`, `batchC`), serves local images securely over HTTP, and records blind dual-rater judgments (`rater_1` and `rater_2`).
3. **Reliability Receipt (`ctrain score`):** Outputs Cohen's kappa and Wilson 95% confidence intervals.

## Run End-to-End

```bash
python -m examples.shape_images.run_shape_pipeline
```

## Launch Interactive Image Flashcards Directly from Folder

```bash
python -m examples.shape_images.generate_sample_shapes
ctrain start examples/shape_images/assets \
  --prompt "Which geometric shape is shown?" \
  --labels "Circle,Square,Triangle,Empty" \
  --port 8788
```

Then open `http://127.0.0.1:8788/?reviewer=rater_1` and press `T` for Dark Mode.
