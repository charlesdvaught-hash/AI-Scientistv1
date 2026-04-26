from datetime import datetime
import argparse
import json
import multiprocessing
import os
import time
import re
from ai_scientist.llm import create_client, get_response_from_llm, extract_json_between_markers
from TheChooser.recipes import *

def worker(task_list, result_queue, model_name):
    """
    特定のモデルに対するタスクリストを実行するワーカープロセス。
    Worker process that executes a list of tasks for a specific model.
    """
    try:
        client, client_model = create_client(model_name)
    except Exception as e:
        print(f"Worker for {model_name} failed to initialize: {e}")
        return

    for task in task_list:
        task_type = task['type']
        payload = task['payload']

        start_time = time.time()
        try:
            if task_type == "idea_gen":
                # アイデア生成の初期プロンプト
                system_msg = IDEA_GEN_SYSTEM
                prompt = IDEA_FIRST_PROMPT.format(**payload)
                content, msg_history = get_response_from_llm(
                    prompt, client=client, model=client_model,
                    system_message=system_msg, temperature=0.1
                )

                # リフレクション（反省）ループの実行
                num_reflections = payload.get('num_reflections', 1)
                for i in range(num_reflections - 1):
                    reflection_prompt = IDEA_REFLECTION_PROMPT.format(
                        current_round=i + 2, num_reflections=num_reflections
                    )
                    content, msg_history = get_response_from_llm(
                        reflection_prompt, client=client, model=client_model,
                        system_message=system_msg, msg_history=msg_history, temperature=0.1
                    )
                    if "I am done" in content:
                        break

            elif task_type == "review":
                # 査読タスク
                system_msg = REVIEWER_SYSTEM_PROMPT
                prompt = NEURIPS_FORM + REVIEW_TEMPLATE_INSTRUCTIONS + f"\nPaper:\n{payload['text']}"
                content, _ = get_response_from_llm(
                    prompt, client=client, model=client_model,
                    system_message=system_msg, temperature=0.1
                )

            elif task_type == "code_repair":
                # コード修正タスク
                system_msg = "You are an expert Python coder."
                prompt = LINEAR_FIX_PROMPT.format(**payload)
                content, _ = get_response_from_llm(
                    prompt, client=client, model=client_model,
                    system_message=system_msg, temperature=0.1
                )
            else:
                raise ValueError(f"Unknown task type: {task_type}")

            elapsed = time.time() - start_time
            parsed_json = extract_json_between_markers(content)

            result_queue.put({
                "model": model_name,
                "task": task_type,
                "elapsed": elapsed,
                "success": parsed_json is not None,
                "content": content
            })
        except Exception as e:
            result_queue.put({
                "model": model_name,
                "task": task_type,
                "error": str(e)
            })

def calculate_intelligence_per_gb(score, vram_gb):
    """
    Intelligence-per-GB メトリクスの計算。
    """
    if vram_gb <= 0:
        return score
    return score / vram_gb

def void_analysis(results):
    """
    ベンチマーク結果を Hugging Face のタスクカテゴリにマッピングする「Void Analysis」。
    """
    task_mapping = {
        "idea_gen": "text-generation",
        "review": "summarization",
        "code_repair": "text-generation"
    }

    analysis = {}
    for res in results:
        hf_category = task_mapping.get(res['task'], "unknown")
        if hf_category not in analysis:
            analysis[hf_category] = []
        analysis[hf_category].append(res.get('success', False))

    report = {}
    for cat, successes in analysis.items():
        report[cat] = {
            "total": len(successes),
            "success_rate": sum(successes) / len(successes) if successes else 0
        }
    return report

def discover_models(hot_folder):
    """
    TheChooser/models/ 内のファイルをモデル名として読み込む。
    """
    discovered = []
    if os.path.exists(hot_folder):
        for f in os.listdir(hot_folder):
            if os.path.isfile(os.path.join(hot_folder, f)):
                discovered.append(f)
    return discovered

def main():
    parser = argparse.ArgumentParser(description="TheChooser: AI Science Benchmarking")
    parser.add_argument("--models", nargs="+", help="評価対象のモデルリスト")
    parser.add_argument("--vram_limit", type=float, default=12.0, help="VRAM制限 (GB)")
    args = parser.parse_args()

    print(f"Benchmarking started at {datetime.now()}")

    hot_folder = "TheChooser/models"
    discovered = discover_models(hot_folder)

    models_to_run = args.models or discovered
    if not models_to_run:
        print("モデルが指定されていないか、hot folderに見つかりません。")
        return

    MODEL_VRAM = {
        "gpt-4o-mini": 0,
        "claude-3-5-sonnet-20241022": 0,
        "llama-3-1-8b": 5.0,
    }

    result_queue = multiprocessing.Queue()

    tasks = [
        {
            "type": "idea_gen",
            "payload": {
                "task_description": "Language Modeling on NanoGPT",
                "code": "def train(): pass",
                "prev_ideas_string": "",
                "num_reflections": 2
            }
        },
        {
            "type": "review",
            "payload": {"text": "This paper proposes a new method for..."}
        }
    ]

    processes = []
    for model in models_to_run:
        # 各ワーカーに全タスクのリストを渡す
        p = multiprocessing.Process(target=worker, args=(tasks, result_queue, model))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    # 結果の収集
    results = []
    while not result_queue.empty():
        results.append(result_queue.get())

    print("\n--- Benchmark Report ---")
    void_report = void_analysis(results)
    print(f"Void Analysis: {json.dumps(void_report, indent=2)}")

    for res in results:
        if "error" in res:
            print(f"Model {res['model']} Error: {res['error']}")
            continue

        vram = MODEL_VRAM.get(res['model'], 0)
        score = 10 if res['success'] else 0
        intel_per_gb = calculate_intelligence_per_gb(score, vram)
        print(f"Model: {res['model']}, Task: {res['task']}, Success: {res['success']}, Intelligence-per-GB: {intel_per_gb:.2f}")

if __name__ == "__main__":
    main()
