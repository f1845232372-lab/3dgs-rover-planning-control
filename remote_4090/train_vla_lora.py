#!/usr/bin/env python3
"""M4-3 Remote RTX 4090 Script: LoRA SFT & DAgger Fine-Tuning for Qwen2.5-VL Navigation VLA.

Supports both `Qwen/Qwen2.5-VL-7B-Instruct` and edge-lightweight `Qwen/Qwen2.5-VL-3B-Instruct`:
- Pure-Python `--dry-run` mode validates JSONL schema, image paths, action balance, waypoint bounds,
  and episode-disjoint train/val splits on Windows (no `transformers`/`peft` required).
- Full BF16 + LoRA training mode on RTX 4090 uses exact assistant-only loss masking
  (`labels[:prompt_len] = -100`), gradient checkpointing, cosine warmup, and supports resuming
  from `--resume-lora` for iterative DAgger rounds.
- Built-in offline validator computes `json_parse_rate`, `waypoint_ade_m`, `waypoint_fde_m`,
  `semantic_action_acc`, and `speed_mae_mps` on `val.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vla_planner import VLAConfig, parse_vla_json_response


def load_jsonl_records(jsonl_path: Path) -> List[dict]:
    records: List[dict] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                records.append(json.loads(raw))
            except Exception as exc:
                raise ValueError(f"Malformed JSON at {jsonl_path}:{line_no}: {exc}") from exc
    return records


def validate_dataset(
    data_root: Path,
    train_jsonl: Path,
    val_jsonl: Optional[Path] = None,
) -> dict:
    """Validate images, prompts, assistant JSON labels, and waypoint bounds without heavy deps."""
    required_keys = ("id", "image", "system", "user", "assistant")
    dummy_pose = np.zeros(3, dtype=np.float64)
    vcfg = VLAConfig(num_waypoints=4)

    def _check_split(name: str, recs: List[dict]) -> Tuple[dict, set]:
        action_counts: Dict[str, int] = {}
        ep_ids = set()
        all_wps: List[np.ndarray] = []
        speeds: List[float] = []
        missing_imgs = 0
        parse_ok = 0

        for i, rec in enumerate(recs):
            for k in required_keys:
                if k not in rec:
                    raise KeyError(f"[{name}] Record #{i} missing required field {k!r}")
            img_path = Path(rec["image"])
            if not img_path.is_absolute():
                img_path = data_root / img_path
            if not img_path.exists():
                missing_imgs += 1

            act = parse_vla_json_response(str(rec["assistant"]), dummy_pose, vcfg)
            if act.parse_ok:
                parse_ok += 1
                action_counts[act.semantic_action] = action_counts.get(act.semantic_action, 0) + 1
                all_wps.append(act.waypoints_ego)
                speeds.append(float(act.target_speed))
            if "episode_id" in rec:
                ep_ids.add(int(rec["episode_id"]))

        if missing_imgs > 0:
            raise FileNotFoundError(f"[{name}] {missing_imgs} image file(s) missing under {data_root}")
        if parse_ok != len(recs):
            raise ValueError(f"[{name}] Only {parse_ok}/{len(recs)} assistant JSON labels parsed cleanly.")

        wps_cat = np.vstack(all_wps) if all_wps else np.empty((0, 2), dtype=np.float64)
        split_stats = {
            "count": len(recs),
            "episodes": len(ep_ids),
            "json_parse_rate": float(parse_ok / max(len(recs), 1)),
            "action_distribution": dict(sorted(action_counts.items())),
            "ego_x_range_m": [round(float(np.min(wps_cat[:, 0])), 3), round(float(np.max(wps_cat[:, 0])), 3)] if len(wps_cat) else [0.0, 0.0],
            "ego_y_range_m": [round(float(np.min(wps_cat[:, 1])), 3), round(float(np.max(wps_cat[:, 1])), 3)] if len(wps_cat) else [0.0, 0.0],
            "speed_range_mps": [round(float(min(speeds)), 3), round(float(max(speeds)), 3)] if speeds else [0.0, 0.0],
        }
        return split_stats, ep_ids

    train_recs = load_jsonl_records(train_jsonl)
    train_stats, train_eps = _check_split("train", train_recs)
    report: dict = {"data_root": str(data_root), "train_jsonl": str(train_jsonl), "train": train_stats}

    if val_jsonl is not None and val_jsonl.exists():
        val_recs = load_jsonl_records(val_jsonl)
        val_stats, val_eps = _check_split("val", val_recs)
        overlap = sorted(train_eps & val_eps)
        report["val_jsonl"] = str(val_jsonl)
        report["val"] = val_stats
        report["episode_overlap"] = overlap

    return report


def _resolve_image(data_root: Path, img_rel: str) -> Image.Image:
    p = Path(img_rel)
    if not p.is_absolute():
        p = data_root / p
    return Image.open(p).convert("RGB")


def _build_training_tensors(processor, record: dict, data_root: Path, device):
    """Tokenize one multimodal sample with exact assistant-only loss masking."""
    import torch

    pil_img = _resolve_image(data_root, record["image"])
    prompt_msgs = [
        {"role": "system", "content": [{"type": "text", "text": record["system"]}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_img},
                {"type": "text", "text": record["user"]},
            ],
        },
    ]
    full_msgs = prompt_msgs + [
        {"role": "assistant", "content": [{"type": "text", "text": record["assistant"]}]},
    ]

    prompt_text = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    full_text = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)

    prompt_inputs = processor(text=[prompt_text], images=[pil_img], return_tensors="pt")
    full_inputs = processor(text=[full_text], images=[pil_img], return_tensors="pt")

    prompt_len = int(prompt_inputs["input_ids"].shape[1])
    labels = full_inputs["input_ids"].clone()
    labels[:, :prompt_len] = -100

    batch = {k: v.to(device) for k, v in full_inputs.items()}
    batch["labels"] = labels.to(device)
    return batch


def evaluate_vla_checkpoint(
    model,
    processor,
    val_records: List[dict],
    data_root: Path,
    max_eval_samples: int = 120,
    max_new_tokens: int = 220,
    out_json: Optional[Path] = None,
) -> dict:
    """Greedy offline validation measuring JSON validity, ADE/FDE, action accuracy, and speed MAE."""
    import torch

    model.eval()
    subset = val_records[:max_eval_samples]
    dummy_pose = np.zeros(3, dtype=np.float64)
    vcfg = VLAConfig(num_waypoints=4)

    n_ok = 0
    n_act_match = 0
    ades: List[float] = []
    fdes: List[float] = []
    spd_errs: List[float] = []

    for rec in subset:
        gt = parse_vla_json_response(str(rec["assistant"]), dummy_pose, vcfg)
        pil_img = _resolve_image(data_root, rec["image"])
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": rec["system"]}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": rec["user"]},
                ],
            },
        ]
        prompt_text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt_text], images=[pil_img], return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        trimmed = gen_ids[:, inputs.input_ids.shape[1] :]
        raw_out = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        pred = parse_vla_json_response(raw_out, dummy_pose, vcfg)

        if not pred.parse_ok:
            continue
        n_ok += 1
        if pred.semantic_action == gt.semantic_action:
            n_act_match += 1
        spd_errs.append(abs(float(pred.target_speed) - float(gt.target_speed)))

        m = min(len(pred.waypoints_ego), len(gt.waypoints_ego))
        if m > 0:
            dists = np.linalg.norm(pred.waypoints_ego[:m] - gt.waypoints_ego[:m], axis=1)
            ades.append(float(np.mean(dists)))
            fdes.append(float(dists[-1]))

    metrics = {
        "eval_samples": len(subset),
        "json_parse_rate": float(n_ok / max(len(subset), 1)),
        "semantic_action_acc": float(n_act_match / max(n_ok, 1)),
        "waypoint_ade_m": float(np.mean(ades)) if ades else float("nan"),
        "waypoint_fde_m": float(np.mean(fdes)) if fdes else float("nan"),
        "speed_mae_mps": float(np.mean(spd_errs)) if spd_errs else float("nan"),
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[Eval Metrics]", json.dumps(metrics, indent=2))
    return metrics


def train_lora(args: argparse.Namespace) -> None:
    """Run BF16 + LoRA fine-tuning of Qwen2.5-VL-7B/3B on remote RTX 4090."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    train_records = load_jsonl_records(args.train_jsonl)
    val_records = load_jsonl_records(args.val_jsonl) if args.val_jsonl and args.val_jsonl.exists() else []

    print(f"[Train] Loading base model: {args.model_id} (bfloat16) ...")
    processor = AutoProcessor.from_pretrained(args.model_id)
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()

    if args.resume_lora:
        print(f"[Train] Resuming LoRA adapter for DAgger round: {args.resume_lora}")
        model = PeftModel.from_pretrained(base_model, args.resume_lora, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
        )
        model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )
    steps_per_epoch = max(1, math.ceil(len(train_records) / max(args.grad_accum, 1)))
    total_opt_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(0.06 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / max(1.0, float(total_opt_steps - warmup_steps))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    rng = np.random.default_rng(args.seed)

    history: List[dict] = []
    opt_step = 0
    t_start = time.perf_counter()
    model.train()

    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(train_records))
        ep_losses: List[float] = []
        optimizer.zero_grad(set_to_none=True)

        for micro_i, idx in enumerate(order, start=1):
            batch = _build_training_tensors(processor, train_records[int(idx)], args.data_root, model.device)
            out = model(**batch)
            loss = out.loss / float(args.grad_accum)
            loss.backward()
            ep_losses.append(float(out.loss.detach().item()))

            if (micro_i % args.grad_accum == 0) or (micro_i == len(order)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % args.log_every == 0 or micro_i == len(order):
                    recent_loss = float(np.mean(ep_losses[-args.log_every * args.grad_accum :]))
                    cur_lr = float(scheduler.get_last_lr()[0])
                    print(
                        f"[Epoch {epoch}/{args.epochs} | Step {opt_step}/{total_opt_steps}] "
                        f"loss={recent_loss:.4f} lr={cur_lr:.2e}"
                    )

        mean_ep_loss = float(np.mean(ep_losses)) if ep_losses else float("nan")
        history.append({"epoch": epoch, "mean_loss": round(mean_ep_loss, 5), "elapsed_s": round(time.perf_counter() - t_start, 1)})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.out_dir))
    processor.save_pretrained(str(args.out_dir))
    train_metrics = {
        "model_id": args.model_id,
        "resume_lora": args.resume_lora,
        "train_samples": len(train_records),
        "epochs": args.epochs,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lr": args.lr,
        "total_time_s": round(time.perf_counter() - t_start, 2),
        "history": history,
    }
    (args.out_dir / "train_metrics.json").write_text(
        json.dumps(train_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[Train Done] Saved LoRA adapter -> {args.out_dir.resolve()}")

    if val_records and not args.skip_eval:
        model.config.use_cache = True
        evaluate_vla_checkpoint(
            model=model,
            processor=processor,
            val_records=val_records,
            data_root=args.data_root,
            max_eval_samples=args.max_eval_samples,
            out_json=args.out_dir / "eval_metrics.json",
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M4-3 Qwen2.5-VL LoRA SFT & DAgger Trainer")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct", help="7B or 3B Instruct")
    parser.add_argument("--data-root", type=Path, default=Path("data") / "vla_dataset")
    parser.add_argument("--train-jsonl", type=Path, default=Path("data") / "vla_dataset" / "train.jsonl")
    parser.add_argument("--val-jsonl", type=Path, default=Path("data") / "vla_dataset" / "val.jsonl")
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints") / "qwen25vl_7b_sft_lora")
    parser.add_argument("--resume-lora", type=str, default=None, help="Existing LoRA dir for DAgger continuation")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--max-eval-samples", type=int, default=120)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Validate dataset schema & images without GPU/HF")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    val_p = args.val_jsonl if (args.val_jsonl and args.val_jsonl.exists()) else None
    report = validate_dataset(args.data_root, args.train_jsonl, val_p)
    print("[Dataset Validation OK]")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not args.dry_run:
        train_lora(args)
