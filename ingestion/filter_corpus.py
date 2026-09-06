"""Score existing webpages for relevance, using one model worker per GPU."""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import parse_object, write_json
from filter_prompt import SYSTEM_INSTRUCTIONS, TASK_PROMPT

MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"


def judge_worker(gpu_id, pages, output_folder, threshold):
    import torch
    from transformers import pipeline

    torch.cuda.set_device(gpu_id)
    model = pipeline(
        "text-generation",
        model=MODEL_NAME,
        device="cuda:" + str(gpu_id),
        model_kwargs={"local_files_only": True, "torch_dtype": torch.bfloat16},
    )

    kept = []
    dropped = []
    errors = []
    output_folder = Path(output_folder)

    for position, page in enumerate(pages, start=1):
        messages = [
            {"role": "system", "content": SYSTEM_INSTRUCTIONS},
            {"role": "user", "content": TASK_PROMPT.format(text=page["text"])},
        ]
        output = model(
            messages,
            max_new_tokens=64,
            temperature=0.1,
            top_p=0.8,
            top_k=20,
            do_sample=True,
            return_full_text=False,
        )
        raw_output = output[0]["generated_text"].strip()

        try:
            judgment = parse_object(raw_output)
            score = float(judgment["score"])
            if not 0.0 <= score <= 1.0:
                raise ValueError("Relevance score must be between zero and one")
        except (ValueError, KeyError, TypeError) as error:
            errors.append({"url": page.get("url", ""), "error": str(error), "raw_output": raw_output})
            continue

        result = page.copy()
        result["score"] = score
        result["reason"] = str(judgment.get("reason", ""))

        if score >= threshold:
            kept.append(result)
        else:
            dropped.append(result)

        if position % 200 == 0:
            save_worker_output(output_folder, gpu_id, kept, dropped, errors)
            print("GPU", gpu_id, "processed", position, "pages", flush=True)

    save_worker_output(output_folder, gpu_id, kept, dropped, errors)


def save_worker_output(folder, gpu_id, kept, dropped, errors):
    prefix = "worker_" + str(gpu_id)
    write_json(folder / (prefix + "_kept.json"), kept)
    write_json(folder / (prefix + "_dropped.json"), dropped)
    write_json(folder / (prefix + "_errors.json"), errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.35)
    args = parser.parse_args()

    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Submit this script through SLURM, not on a login node")
    if args.workers < 1 or not 0 <= args.threshold <= 1:
        parser.error("Invalid worker count or threshold")
    if args.output.exists():
        raise FileExistsError("Choose a new output folder to keep previous results")

    import torch
    import torch.multiprocessing as multiprocessing

    if torch.cuda.device_count() < args.workers:
        raise RuntimeError("Requested workers exceed allocated GPUs")

    pages = json.loads(args.input.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True)
    context = multiprocessing.get_context("spawn")
    processes = []
    pages_per_worker = len(pages) // args.workers

    for gpu_id in range(args.workers):
        start = gpu_id * pages_per_worker
        end = start + pages_per_worker
        if gpu_id == args.workers - 1:
            end = len(pages)

        process = context.Process(
            target=judge_worker,
            args=(gpu_id, pages[start:end], str(args.output), args.threshold),
        )
        process.start()
        processes.append(process)

    failed = False
    for process in processes:
        process.join()
        if process.exitcode != 0:
            failed = True
    if failed:
        raise RuntimeError("A worker failed; partial outputs were retained")

    kept = []
    dropped = []
    errors = []
    for gpu_id in range(args.workers):
        prefix = "worker_" + str(gpu_id)
        kept.extend(json.loads((args.output / (prefix + "_kept.json")).read_text()))
        dropped.extend(json.loads((args.output / (prefix + "_dropped.json")).read_text()))
        errors.extend(json.loads((args.output / (prefix + "_errors.json")).read_text()))

    write_json(args.output / "wsu_pages_clean.json", kept)
    write_json(args.output / "wsu_pages_dropped.json", dropped)
    write_json(args.output / "judge_errors.json", errors)
    print("Kept:", len(kept), "Dropped:", len(dropped), "Invalid judgments:", len(errors))


if __name__ == "__main__":
    main()
