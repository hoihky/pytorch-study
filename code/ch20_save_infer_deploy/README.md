# Chapter 20 lab — Save, inference, and lightweight deployment

Companion script for `book/en/20-save-infer-deploy.md`.

The lab trains `TinyScoreNet`, writes a `state_dict` checkpoint with the train-set scaler, reloads the weights, switches to `eval()` mode, and compares batch inference with single-sample inference.

## Run

From the repository root:

```bash
python -m code.ch20_save_infer_deploy.main
```

Default `--mode all` trains, saves, and infers. Other useful flags:

```bash
python -m code.ch20_save_infer_deploy.main --mode train --epochs 12
python -m code.ch20_save_infer_deploy.main --mode infer
python -m code.ch20_save_infer_deploy.main --mode infer --features 0.2,-1.1,0.0,0.4,0.3
```

CPU is enough. The checkpoint and loss plot land in `code/ch20_save_infer_deploy/outputs/`.

## What to inspect

- The saved file is a dictionary: `state_dict`, feature mean/std, class names, and a small `extra` block.
- After `load_state_dict`, the script calls `model.eval()` before predicting.
- Two train-mode forwards on the same batch should disagree because dropout is on; two eval-mode forwards should match.
- Batch predictions and row-by-row predictions should agree.
