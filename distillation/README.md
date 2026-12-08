# Knowledge distillation

The smoke trainer uses a frozen Qwen2.5-3B-Instruct target to score the first answer prediction after each formatted retrieval prompt. It trains a LoRA adapter on the Qwen2.5-0.5B-Instruct draft by minimizing full-vocabulary forward KL, `KL(target || draft)`, on those same prefixes. Only rows marked `train` are eligible.

## Run the smoke test

Use a host with CUDA-enabled PyTorch 2.3 or later and enough GPU memory for the 3B target. The target and draft are loaded in separate phases. Run from the repository root.

```powershell
python -m pip install transformers==4.57.3 accelerate==1.10.1 peft==0.17.1
python -m models.prepare_models --weights both
python -m data.generate_retrieval --offline
python -m distillation.train_kd --output-dir checkpoints/kd-smoke
```

The default smoke run samples two training prefixes of up to 1,100 tokens with seed 42 and trains for two epochs at batch size 1. Use `--accumulation-steps` to combine gradients from multiple prefixes per optimizer step. The model revisions and prompt format come from the same [model setup and retrieval commands](../data/README.md#paired-retrieval-data) Student A uses.

The checkpoint directory contains the PEFT adapter and `run.json`. The manifest records the pinned model revisions, dataset checksum, selected sample IDs, training settings, token counts, and separate teacher-scoring and training times. The initial and final KL values are measured on the selected training prefixes and serve as a sanity check. Use a fresh output directory for each run.

Student A can reload the adapter with `PeftModel.from_pretrained(base_draft, checkpoint_dir, device_map={"": device})`, where `base_draft` is the pinned draft model and `device` is the device on which it was loaded. Keep checkpoint files out of Git and share the checkpoint directory and run manifest. [PEFT LoRA reference](https://huggingface.co/docs/peft/en/package_reference/lora)
