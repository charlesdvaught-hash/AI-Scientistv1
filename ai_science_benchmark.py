import os
import json
import time
import argparse
from TheChooser.chooser_engine import ModelManager, SwarmEngine, Evaluator

class AIScienceBenchmarkRunner:
    def __init__(self, base_dir="TheChooser", curl_log_path="benchmark_curl.log"):
        self.base_dir = base_dir
        self.curl_log_path = curl_log_path
        self.mm = ModelManager(base_dir)
        self.models = self.mm.discover_models()
        self.engine = SwarmEngine(self.models)
        self.evaluator = Evaluator(self.models[0] if self.models else None)

        task_path = os.path.join(base_dir, "tasks", "ai_science_benchmark.json")
        with open(task_path, "r") as f:
            self.tasks = json.load(f)

    def log_curl(self, model_config, prompt, system_message):
        url = model_config["url"]
        payload = {
            "messages": [
                {"role": "system", "content": system_message},
                {"role": "user", "content": prompt}
            ],
            "max_tokens": 400,
            "temperature": 0.3
        }
        curl_cmd = f"curl -X POST {url} -H 'Content-Type: application/json' -d '{json.dumps(payload)}'\n"
        with open(self.curl_log_path, "a") as f:
            f.write(f"# Task for model {model_config['name']}\n")
            f.write(curl_cmd)
            f.write("-" * 40 + "\n")

    def run_benchmark(self):
        if not self.models:
            print("No verified models available. Please ensure models are running and registered in TheChooser/models/.")
            return

        print(f"🚀 Starting AI Science Benchmark with {len(self.models)} models.")
        results = {"timestamp": int(time.time()), "runs": []}

        # Ensure results directory exists
        results_dir = os.path.join(self.base_dir, "results")
        if not os.path.exists(results_dir):
            os.makedirs(results_dir)

        for model in self.models:
            print(f"  Testing Model: {model['name']}...")
            for task in self.tasks:
                print(f"    Task: {task['name']}...")
                system_message = "You are an expert AI scientist and researcher."

                # Log curl command
                self.log_curl(model, task["prompt"], system_message)

                # Call model
                res = self.engine.call_model(model, task["prompt"], system_message=system_message)

                if res["success"]:
                    eval_res = self.evaluator.score_response(task, res["text"], self.engine)
                    run_data = {
                        "model": model["name"],
                        "task_id": task["id"],
                        "category": task["category"],
                        "success": True,
                        "score": eval_res["final_score"],
                        "latency": res["latency"],
                        "tokens": res["tokens"],
                        "response": res["text"],
                        "metrics": eval_res["metrics"],
                        "error": None
                    }
                    results["runs"].append(run_data)
                    print(f"      Score: {eval_res['final_score']:.2f} | Latency: {res['latency']:.2f}s")
                else:
                    print(f"      FAILED: {res.get('error', 'Unknown error')}")
                    results["runs"].append({
                        "model": model["name"],
                        "task_id": task["id"],
                        "category": task["category"],
                        "success": False,
                        "score": 0.0,
                        "latency": 0.0,
                        "tokens": 0,
                        "response": "",
                        "metrics": {},
                        "error": res.get("error")
                    })

        self.save_results(results)
        return results

    def save_results(self, results):
        filename = f"ai_science_results_{results['timestamp']}.json"
        path = os.path.join(self.base_dir, "results", filename)
        with open(path, "w") as f:
            json.dump(results, f, indent=4)
        print(f"\n✅ Benchmark complete. Detailed results saved to {path}")
        print(f"📜 Curl logs saved to {self.curl_log_path}")

def main():
    parser = argparse.ArgumentParser(description="AI Science Benchmark Runner")
    parser.add_argument("--base-dir", type=str, default="TheChooser", help="Base directory for TheChooser")
    parser.add_argument("--curl-log", type=str, default="benchmark_curl.log", help="Path to save curl logs")
    args = parser.parse_args()

    runner = AIScienceBenchmarkRunner(base_dir=args.base_dir, curl_log_path=args.curl_log)
    runner.run_benchmark()

if __name__ == "__main__":
    main()
