#!/usr/bin/env python3
"""Verifier training on the candidate cache, one process per GPU (torchrun; one GPU also works).

* each rank holds a full model copy; a DistributedSampler splits the mixed dataset across ranks;
* LoRA gradients are averaged across ranks before every optimizer step (effective batch = world x grad_accum);
* LoRA weights are broadcast from rank 0 at start; rank 0 logs and saves (adapter + training_state.pt);
* --auto-resume picks the latest checkpoint_* with training_state.pt; the sampler skips the batches already done.

torchrun --nproc_per_node=2 -m grv_sam3.verify.train --config work/verify/train.yaml --auto-resume
"""

from __future__ import annotations

import argparse
import json
import os
import time
import shutil

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Sampler
from torch.utils.data.distributed import DistributedSampler

from grv_sam3.paths import REPO_ROOT


class SkipSampler(Sampler):
    """DistributedSampler for one epoch, minus the first `skip` indices of this rank."""

    def __init__(self, base: DistributedSampler, skip: int = 0):
        self.base, self.skip = base, int(skip)

    def __iter__(self):
        return iter(list(self.base)[self.skip :])

    def __len__(self):
        return max(0, len(self.base) - self.skip)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--auto-resume", action="store_true")
    ap.add_argument("--resume-from", default="")
    ap.add_argument(
        "--max-oom-skips",
        type=int,
        default=50,
        help="CUDA OOM on any rank -> BOTH ranks drop that step (logged to oom_skips_rank*.jsonl); "
        "stop when more than this many steps were dropped in the whole run",
    )
    a = ap.parse_args(argv)
    config_path = os.path.abspath(a.config)
    os.chdir(REPO_ROOT)  # configs use repository-relative paths

    from grv_sam3.verify import train_utils as tr
    from grv_sam3.verify.model import Qwen3VLCandidateMatcher
    from grv_sam3.verify.train_data import build_training_dataset, load_base_config

    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        dist.init_process_group("nccl")
        rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local = 0, 1, 0
    torch.cuda.set_device(local)
    main_proc = rank == 0

    def log(*x):
        if main_proc:
            print(*x, flush=True)

    train_cfg = tr.load_yaml(config_path)
    base_cfg, _ = load_base_config(train_cfg, config_path, str(REPO_ROOT))
    data_cfg, ts, model_cfg = (
        train_cfg.get("data", {}),
        train_cfg.get("train", {}),
        train_cfg.get("model", {}),
    )
    seed = int(train_cfg.get("seed", 42))
    tr.set_seed(seed)

    dataset, infos = build_training_dataset(
        global_base_cfg=base_cfg,
        data_cfg=data_cfg,
        train_cfg_dir=os.path.dirname(config_path),
        repo_root=str(REPO_ROOT),
    )
    for it in infos:
        log(
            f"[dataset] name={it['name']} raw={it.get('raw_samples')} repeats={it.get('repeats')} "
            f"effective={it.get('effective_samples')} cache={it['offline_cache_root']}"
        )
    log(f"[dataset] total={len(dataset)} world={world} per_rank={len(dataset) // world}")

    sampling = train_cfg.get("video_sampling")
    if sampling:
        from grv_sam3.verify.video_sampling import VideoBalancedDataset

        dataset = VideoBalancedDataset(
            dataset, sampling["repeats"], sampling.get("expressions_per_visit", 5), seed
        )
        log(f"[video-sampling] identity={dataset.identity} total={len(dataset)} stats={dataset.stats}")

    grad_accum = int(ts.get("grad_accum", 1))
    if grad_accum != 1:
        raise SystemExit("this trainer supports grad_accum=1 per GPU; scale the batch with more GPUs")
    epochs, max_steps = int(ts.get("epochs", 1)), int(ts.get("max_steps", -1))
    save_every, log_every = int(ts.get("save_every", 200)), int(ts.get("log_every", 10))
    output_dir = os.path.abspath(ts["output_dir"])
    os.makedirs(output_dir, exist_ok=True)

    class _A:  # what the resume helpers read
        resume_from = a.resume_from or None
        auto_resume = a.auto_resume
        init_adapter_from = None

    resume_dir = tr.resolve_resume_dir(_A, train_cfg, output_dir)
    init_dir = tr.resolve_init_adapter_dir(_A, model_cfg, os.path.dirname(config_path))
    load_dir = resume_dir or init_dir
    log(f"[train] resume={resume_dir} init_adapter={init_dir}")

    model = Qwen3VLCandidateMatcher(
        model_path=base_cfg["model"]["mllm_path"],
        attn_loss_weight=float(model_cfg.get("attn_loss_weight", 0.3)),
        attn_loss_layer=int(model_cfg.get("attn_loss_layer", -1)),
        attn_loss_eps=float(model_cfg.get("attn_loss_eps", 1e-6)),
        freeze_visual_encoder=bool(model_cfg.get("freeze_visual_encoder", True)),
        lora_cfg=model_cfg.get("lora"),
        lora_resume_path=load_dir,
        attn_implementation=model_cfg.get("attn_implementation", "sdpa"),
        loss_type=model_cfg.get("loss_type", "attn"),
        align_tau=float(model_cfg.get("align_tau", 1.0)),
        align_similarity=model_cfg.get("align_similarity", "cosine"),
        score_type=model_cfg.get("score_type", "mask_align"),
        mask_context_alpha=float(model_cfg.get("mask_context_alpha", 0.8)),
        context_mode=model_cfg.get("context_mode", "full"),
        listwise_tau=float(model_cfg.get("listwise_tau", 1.0)),
        listwise_neg_policy=model_cfg.get("listwise_neg_policy", "all"),
        listwise_force_pos=bool(model_cfg.get("listwise_force_pos", False)),
        hard_neg_weight=float(model_cfg.get("hard_neg_weight", 0.0)),
        hard_neg_margin=float(model_cfg.get("hard_neg_margin", 0.2)),
        hard_neg_pos_strategy=model_cfg.get("hard_neg_pos_strategy", "max"),
        debug_logits=False,
        debug_logits_topk=5,
        device_map=None,
        device=f"cuda:{local}",
        dtype=getattr(torch, base_cfg["pipeline"].get("dtype", "bfloat16")),
    )
    params = [p for p in model.parameters() if p.requires_grad]
    if ddp:
        for p in params:
            dist.broadcast(p.data, src=0)
    optimizer = torch.optim.AdamW(
        params, lr=float(ts.get("lr", 1e-5)), weight_decay=float(ts.get("weight_decay", 0.0))
    )

    tr.set_seed(seed + rank)  # independent dropout streams after identical parameter broadcast
    start_epoch = start_batch = global_step = opt_step = oom_skips = 0
    if resume_dir is not None:
        st = torch.load(os.path.join(resume_dir, "training_state.pt"), map_location="cpu", weights_only=False)
        if sampling and st.get("sampling_identity") != dataset.identity:
            raise RuntimeError("Resume sampling/data identity differs from checkpoint")
        optimizer.load_state_dict(st["optimizer"])
        tr.move_optimizer_state_to_param_device(optimizer)
        states = st.get("rank_rng_states")
        tr.restore_rng_state(states[rank] if states else st.get("rng_state"))
        start_epoch, start_batch = int(st.get("epoch", 0)), int(st.get("batch_in_epoch", 0))
        global_step, opt_step = int(st.get("global_step", 0)), int(st.get("optimizer_step", 0))
        oom_skips = int(st.get("oom_skips", 0))
        if int(st.get("grad_accum", grad_accum)) != grad_accum or int(st.get("world_size", world)) != world:
            raise SystemExit("resume needs the same grad_accum and number of GPUs as the checkpoint")
        log(
            f"[resume] epoch={start_epoch} batch_in_epoch={start_batch} global_step={global_step} opt_step={opt_step}"
        )

    def sync_and_step():
        if ddp:
            from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

            groups = {}
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p.data)
                groups.setdefault((p.grad.device, p.grad.dtype), []).append(p.grad)
            for grads in groups.values():
                flat = _flatten_dense_tensors(grads)
                dist.all_reduce(flat, op=dist.ReduceOp.SUM)
                flat.div_(world)
                for grad, averaged in zip(grads, _unflatten_dense_tensors(flat, grads)):
                    grad.copy_(averaged)
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in params):
            raise RuntimeError("Non-finite gradient; stopped without saving")
        grad_norm = torch.nn.utils.clip_grad_norm_(
            params, float(ts.get("max_grad_norm", 1.0)), error_if_nonfinite=True
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return float(grad_norm)

    def save(path, epoch, batch_in_epoch, completed_steps):
        rng = tr.capture_rng_state()
        states = [None] * world
        if ddp:
            dist.all_gather_object(states, rng)
        else:
            states[0] = rng
        if main_proc:
            tmp = path + ".incomplete"
            if os.path.exists(tmp):
                shutil.rmtree(tmp)
            os.makedirs(tmp)
            model.save(tmp)
            torch.save(
                {
                    "epoch": epoch,
                    "batch_in_epoch": batch_in_epoch,
                    "global_step": completed_steps,
                    "optimizer_step": opt_step,
                    "grad_accum": grad_accum,
                    "world_size": world,
                    "oom_skips": oom_skips,
                    "sampling_identity": getattr(dataset, "identity", None),
                    "optimizer": optimizer.state_dict(),
                    "rank_rng_states": states,
                    "rng_state": states[0],
                },
                os.path.join(tmp, "training_state.pt"),
            )
            if os.path.exists(path):
                raise RuntimeError(f"Refusing to overwrite existing checkpoint {path}")
            os.rename(tmp, path)
            print(f"[checkpoint] {path}", flush=True)
        if ddp:
            dist.barrier()

    if len(dataset) < world:
        raise RuntimeError("Training dataset smaller than world size")
    model.train()
    t_run = time.time()
    done = False
    last_epoch, last_batch = start_epoch, start_batch
    for epoch in range(start_epoch, epochs):
        if sampling:
            dataset.set_epoch(epoch)
            if main_proc:
                with open(os.path.join(output_dir, f"sampling_epoch_{epoch}.json"), "w") as f:
                    json.dump(
                        dict(
                            identity=dataset.identity,
                            domains=dataset.stats,
                            total=len(dataset),
                            dropped_for_equal_ranks=len(dataset) % world,
                        ),
                        f,
                        indent=2,
                    )
        base = DistributedSampler(
            dataset, num_replicas=world, rank=rank, shuffle=True, seed=seed, drop_last=True
        )
        base.set_epoch(epoch)
        skip = start_batch if epoch == start_epoch else 0
        loader = DataLoader(
            dataset,
            batch_size=1,
            sampler=SkipSampler(base, skip),
            num_workers=int(ts.get("num_workers", 2)),
            pin_memory=True,
            collate_fn=tr.passthrough_collate,
        )
        n_epoch = len(base)
        for bi, batch in enumerate(loader, start=skip):
            t0 = time.time()
            out = loss = None
            grad_norm = None
            # flags[0] = CUDA OOM on this rank, flags[1] = non-finite loss on this rank. One collective per
            # step AFTER forward/backward, so a rank that failed never skips a collective the other one makes.
            flags = torch.zeros(2, device=f"cuda:{local}")
            try:
                out = model(batch)
                loss = out["loss"] / grad_accum
                if not torch.isfinite(loss.detach()).all():
                    flags[1] = 1
                elif loss.requires_grad:
                    loss.backward()
            except RuntimeError as err:
                if not tr.is_oom_error(err):
                    raise
                out = None
                flags[0] = 1
            local_oom = bool(flags[0].item())
            if ddp:
                dist.all_reduce(flags, op=dist.ReduceOp.MAX)
            if flags[1].item():
                raise RuntimeError(
                    f"Non-finite loss at step {global_step} ({batch.get('dataset_name')} "
                    f"{batch.get('video_id')}/{batch.get('exp_id')}); stopped without saving"
                )
            if flags[0].item():
                # same decision on every rank: drop this step's gradients everywhere, record which sample did it
                optimizer.zero_grad(set_to_none=True)
                out = loss = None
                model._loss_capture = None  # release hook-held graph before empty_cache
                torch.cuda.empty_cache()
                oom_skips += 1
                with open(
                    os.path.join(output_dir, f"oom_skips_rank{rank}.jsonl"), "a", encoding="utf-8"
                ) as f:
                    f.write(
                        json.dumps(
                            {
                                "global_step": global_step,
                                "epoch": epoch,
                                "batch_in_epoch": bi,
                                "dataset": batch.get("dataset_name"),
                                "video_id": batch.get("video_id"),
                                "exp_id": batch.get("exp_id"),
                                "cands": len(batch.get("candidates", [])),
                                "local_oom": local_oom,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                if main_proc:
                    print(
                        f"[oom-skip] step {global_step} dropped on all ranks ({oom_skips} so far)", flush=True
                    )
                if oom_skips > a.max_oom_skips:
                    raise RuntimeError(
                        f"{oom_skips} OOM-dropped steps > --max-oom-skips {a.max_oom_skips}; "
                        f"see {output_dir}/oom_skips_rank*.jsonl"
                    )
            elif (global_step + 1) % grad_accum == 0:
                grad_norm = sync_and_step()
                opt_step += 1
                if save_every > 0 and opt_step % save_every == 0:
                    save(
                        os.path.join(output_dir, f"checkpoint_{global_step + 1}"),
                        epoch,
                        bi + 1,
                        global_step + 1,
                    )
            if out is not None and global_step % log_every == 0:
                el = time.time() - t_run
                left = (n_epoch * (epochs - epoch) - bi - 1) * el / max(1, global_step + 1 - start_batch)
                values = torch.tensor(
                    [
                        float(out[k].detach()) if out.get(k) is not None else 0.0
                        for k in ["loss", "loss_cls", "loss_rank", "loss_attn"]
                    ],
                    device=f"cuda:{local}",
                )
                memory = torch.tensor(torch.cuda.max_memory_allocated(local) / 2**30, device=f"cuda:{local}")
                if ddp:
                    dist.all_reduce(values)
                    values.div_(world)
                    dist.all_reduce(memory, op=dist.ReduceOp.MAX)
                if main_proc:
                    record = dict(
                        step=global_step + 1,
                        optimizer_step=opt_step,
                        epoch=epoch,
                        batch_in_epoch=bi + 1,
                        loss=values[0].item(),
                        loss_cls=values[1].item(),
                        loss_rank=values[2].item(),
                        loss_attn=values[3].item(),
                        grad_norm=grad_norm,
                        lr=optimizer.param_groups[0]["lr"],
                        peak_memory_gib=memory.item(),
                        elapsed_seconds=el,
                        eta_hours=left / 3600,
                        oom_skips=oom_skips,
                    )
                    with open(os.path.join(output_dir, "metrics.jsonl"), "a") as f:
                        f.write(json.dumps(record) + "\n")
                    print(
                        f"step {global_step+1} | {bi + 1}/{n_epoch} | mean_loss {values[0].item():.4f} | "
                        f"cls {values[1].item():.4f} | grad {grad_norm} | peak {memory.item():.1f}GiB | "
                        f"{time.time()-t0:.2f}s | eta {left/3600:.1f} h",
                        flush=True,
                    )
                    try:
                        from grv_sam3.verify.curves import plot

                        plot(output_dir)
                    except Exception as exc:
                        print(f"[plot-warning] {exc}", flush=True)
            global_step += 1
            last_epoch, last_batch = epoch, bi + 1
            if max_steps > 0 and global_step >= max_steps:
                done = True
                break
        if done:
            break
    if global_step % grad_accum:
        raise RuntimeError("Unflushed accumulation: use grad_accum=1 for this release")
    save(os.path.join(output_dir, "final"), last_epoch, last_batch, global_step)
    if main_proc:
        with open(os.path.join(output_dir, "final", "run_stats.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "global_step": global_step,
                    "optimizer_step": opt_step,
                    "oom_skips": oom_skips,
                    "world_size": world,
                },
                f,
                indent=2,
            )
    if ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
