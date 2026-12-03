import json
import random
from datetime import datetime
from pathlib import Path


def main() -> None:
    print("Importing vLLM helpers and PyTorch...", flush=True)
    from cs336_alignment.vllm_utils import VLLMServer
    from cs336_alignment.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn

    project_root = Path(__file__).resolve().parents[1]
    model_path = project_root / "models" / "OLMo-2-0425-1B"
    with (project_root / "data/gsm8k/test.jsonl").open(encoding="utf-8") as file:
        examples = [json.loads(line) for line in file if line.strip()]
    # For a quick check, uncomment the next line.
    # examples = examples[:8]
    batch_size = 16
    output_dir = project_root / "results" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output_dir.mkdir(parents=True)
    print(f"Evaluating {len(examples)} questions; results: {output_dir}", flush=True)
    prompt_configs = [
        ("question_only", "question_only.prompt", question_only_reward_fn),
        ("r1_zero", "r1_zero.prompt", r1_zero_reward_fn),
        ("r1_zero_three_shot", "r1_zero_three_shot_gsm8k.prompt", r1_zero_reward_fn),
    ]

    server = VLLMServer(model_id=str(model_path), gpu=0, logging_level="INFO")
    try:
        print(f"Starting vLLM with model: {model_path}", flush=True)
        server.start()

        print("vLLM is ready. Generating responses...", flush=True)
        summary = {}
        for name, filename, reward_fn in prompt_configs:
            template = (project_root / "cs336_alignment/prompts" / filename).read_text(encoding="utf-8")
            sampling_params = {
                "temperature": 1.0,
                "max_tokens": 512,
                "n": 1,
                "seed": 0,
            }
            # The supplied server uses top_p=1.0 by default for this model.
            if name != "question_only":
                sampling_params.update(stop=["</answer>"], include_stop_str_in_output=True)

            records = []
            with (output_dir / f"{name}.jsonl").open("w", encoding="utf-8") as file:
                for start in range(0, len(examples), batch_size):
                    batch = examples[start:start + batch_size]
                    prompts = [template.format(question=e["question"]) for e in batch]
                    results = server.generate_completions(prompts, sampling_params)
                    for offset, (example, prompt, result) in enumerate(zip(batch, prompts, results, strict=True)):
                        ground_truth = example["answer"].split("####")[-1].strip()
                        rewards = reward_fn(result.text, ground_truth)
                        # 1: correct; 2: format OK, answer wrong; 3: format and answer wrong.
                        category = 1 if rewards["answer_reward"] else (2 if rewards["format_reward"] else 3)
                        record = {
                            "example_id": start + offset, "question": example["question"],
                            "prompt": prompt, "response": result.text, "ground_truth": ground_truth,
                            "rewards": rewards, "category": category, "finish_reason": result.finish_reason,
                        }
                        records.append(record)
                        file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    file.flush()
                    print(f"[{name}] {len(records)}/{len(examples)}", flush=True)

            counts = {str(c): sum(r["category"] == c for r in records) for c in (1, 2, 3)}
            summary[name] = {
                "num_examples": len(records), "category_counts": counts,
                "accuracy": counts["1"] / len(records),
                "format_rate": (counts["1"] + counts["2"]) / len(records),
            }
            (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"[{name}] {summary[name]}", flush=True)

            rng = random.Random(0)
            with (output_dir / f"{name}_review.jsonl").open("w", encoding="utf-8") as file:
                for category in (1, 2, 3):
                    candidates = [r for r in records if r["category"] == category]
                    for record in rng.sample(candidates, min(10, len(candidates))):
                        file.write(json.dumps(record, ensure_ascii=False) + "\n")
    finally:
        print("Stopping vLLM...", flush=True)
        server.stop()


if __name__ == "__main__":
    main()
