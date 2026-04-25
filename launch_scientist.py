import argparse
import json
import os
import os.path as osp
import shutil
import sys
from datetime import datetime

from aider.coders import Coder
from aider.io import InputOutput
from aider.models import Model

from ai_scientist.generate_ideas import generate_ideas, check_idea_novelty
from ai_scientist.llm import create_client, AVAILABLE_LLMS
from ai_scientist.perform_experiments import perform_experiments
from ai_scientist.perform_review import perform_review, load_paper, perform_improvement
from ai_scientist.perform_writeup import perform_writeup, generate_latex

NUM_REFLECTIONS = 3
PHASES = ["ideate", "novelty", "experiment", "writeup", "review"]
STATE_FILE = "run_state.json"


def print_time():
    print(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))


# ── State ────────────────────────────────────────────────────────────────────

def load_state(run_dir):
    path = osp.join(run_dir, STATE_FILE)
    if osp.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"phases_completed": []}


def save_state(run_dir, state):
    os.makedirs(run_dir, exist_ok=True)
    with open(osp.join(run_dir, STATE_FILE), "w") as f:
        json.dump(state, f, indent=2)


def _phase_key(phase, idea_idx=None):
    return phase if idea_idx is None else f"{phase}:{idea_idx}"


def is_phase_done(state, phase, idea_idx=None):
    return _phase_key(phase, idea_idx) in state.get("phases_completed", [])


def mark_phase_done(state, phase, model, idea_idx=None):
    key = _phase_key(phase, idea_idx)
    if key not in state["phases_completed"]:
        state["phases_completed"].append(key)
    state.setdefault("phase_meta", {})[key] = {
        "timestamp": datetime.now().isoformat(),
        "model": model,
        "endpoint": os.environ.get("OPENAI_BASE_URL", ""),
    }


# ── Paths ────────────────────────────────────────────────────────────────────

def ideas_path(run_dir):
    return osp.join(run_dir, "ideas.json")


def idea_folder(run_dir, idea_idx, idea):
    return osp.join(run_dir, f"{idea_idx:03d}_{idea['Name']}")


def phase_log_path(run_dir, phase):
    n = PHASES.index(phase) + 1
    return osp.join(run_dir, "logs", f"phase_{n}_{phase}.log")


# ── Logging ──────────────────────────────────────────────────────────────────

def open_phase_log(run_dir, phase):
    path = phase_log_path(run_dir, phase)
    os.makedirs(osp.dirname(path), exist_ok=True)
    return open(path, "a")


def log_phase_header(log, phase, model, idea_idx=None):
    log.write(f"\n{'='*60}\n")
    log.write(f"phase:    {phase}\n")
    if idea_idx is not None:
        log.write(f"idea_idx: {idea_idx}\n")
    log.write(f"model:    {model}\n")
    log.write(f"endpoint: {os.environ.get('OPENAI_BASE_URL', '')}\n")
    log.write(f"start:    {datetime.now().isoformat()}\n")
    log.write(f"{'='*60}\n")
    log.flush()


def log_phase_footer(log, artifacts):
    log.write(f"end:      {datetime.now().isoformat()}\n")
    for a in artifacts:
        log.write(f"artifact: {a}\n")
    log.flush()


# ── Guards ───────────────────────────────────────────────────────────────────

def require_file(path, description):
    if not osp.exists(path):
        print(f"ERROR: {description} not found at: {path}", file=sys.stderr)
        sys.exit(1)


def check_latex_dependencies():
    import shutil as _sh
    for dep in ["pdflatex", "chktex"]:
        if _sh.which(dep) is None:
            print(f"ERROR: required LaTeX dependency not found: {dep}", file=sys.stderr)
            return False
    return True


# ── Aider coder factory ──────────────────────────────────────────────────────

def make_coder(model_name, fnames, io):
    base_url = os.environ.get("OPENAI_BASE_URL", "")

    if model_name == "deepseek-coder-v2-0724":
        m = Model("deepseek/deepseek-coder")
    elif model_name == "deepseek-reasoner":
        m = Model("deepseek/deepseek-reasoner")
    elif model_name == "llama3.1-405b":
        m = Model("openrouter/meta-llama/llama-3.1-405b-instruct")
    elif model_name.startswith("ollama/"):
        bare = model_name.split("/", 1)[-1]
        if not base_url:
            print(
                f"ERROR: OPENAI_BASE_URL is not set but model '{model_name}' requires a local endpoint. "
                f"Aider would silently fall back to localhost:11434, which fails in a container. "
                f"Pass -e OPENAI_BASE_URL=http://ollama:11434/v1 to docker run.",
                file=sys.stderr,
            )
            sys.exit(1)
        # openai/ prefix routes Aider through OPENAI_BASE_URL instead of its
        # built-in ollama integration (which hardcodes localhost:11434).
        m = Model(f"openai/{bare}")
    else:
        m = Model(model_name)

    print(f"  Aider coder: model={model_name}  base_url={base_url or '(provider default)'}")
    return Coder.create(
        main_model=m,
        fnames=fnames,
        io=io,
        stream=False,
        use_git=False,
        edit_format="diff",
    )


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_arguments():
    parser = argparse.ArgumentParser(description="Run AI Scientist — one phase per invocation")
    parser.add_argument(
        "--phase",
        type=str,
        choices=PHASES,
        required=True,
        help="Phase to execute: ideate | novelty | experiment | writeup | review",
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        required=True,
        help="Run directory — single source of truth. Bind-mount this as a Docker volume.",
    )
    parser.add_argument(
        "--idea-idx",
        type=int,
        default=None,
        help="Index of idea to process (required for experiment, writeup, review).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run phase even if already marked complete in run_state.json.",
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default="nanoGPT",
        help="Template name under templates/ (e.g. nanoGPT, 2d_diffusion).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="claude-3-5-sonnet-20240620",
        choices=AVAILABLE_LLMS,
        help="Default model for all phases.",
    )
    parser.add_argument("--idea-model",      type=str, default=None, choices=AVAILABLE_LLMS)
    parser.add_argument("--experiment-model",type=str, default=None, choices=AVAILABLE_LLMS)
    parser.add_argument("--fast-model",      type=str, default=None, choices=AVAILABLE_LLMS)
    parser.add_argument("--fix-model",       type=str, default=None, choices=AVAILABLE_LLMS)
    parser.add_argument("--architect-model", type=str, default=None, choices=AVAILABLE_LLMS)
    parser.add_argument("--writeup-model",   type=str, default=None, choices=AVAILABLE_LLMS)
    parser.add_argument(
        "--review-model",
        type=str,
        default="gpt-4o-2024-05-13",
        choices=AVAILABLE_LLMS,
    )
    parser.add_argument("--writeup",  type=str, default="latex", choices=["latex"])
    parser.add_argument("--improvement", action="store_true", help="Run improvement loop after review.")
    parser.add_argument("--num-ideas", type=int, default=50)
    parser.add_argument(
        "--engine",
        type=str,
        default="semanticscholar",
        choices=["semanticscholar", "openalex", "arxiv"],
    )
    parser.add_argument(
        "--skip-idea-generation",
        action="store_true",
        help="Load existing ideas.json instead of calling the LLM.",
    )
    return parser.parse_args()


def resolve_models(args):
    return {
        "idea":       args.idea_model       or args.model,
        "experiment": args.experiment_model or args.model,
        "writeup":    args.writeup_model    or args.model,
        "review":     args.review_model,
        "fast":       args.fast_model       or args.experiment_model or args.model,
        "fix":        args.fix_model        or args.experiment_model or args.model,
        "architect":  args.architect_model  or args.experiment_model or args.model,
    }


def print_next_command(phase, args, idea_idx=None):
    idx = PHASES.index(phase)
    if idx + 1 >= len(PHASES):
        print("\n  All phases complete.")
        return
    nxt = PHASES[idx + 1]
    needs_idx = nxt in ("experiment", "writeup", "review")
    idx_flag = f" --idea-idx {idea_idx}" if needs_idx and idea_idx is not None else ""
    print(f"\n  Next phase: re-run container with --phase {nxt}{idx_flag}")


# ── Phase: ideate ────────────────────────────────────────────────────────────

def run_ideate(args, models, run_dir):
    state = load_state(run_dir)
    if is_phase_done(state, "ideate") and not args.force:
        print("Phase 'ideate' already complete. Use --force to redo.")
        print_next_command("ideate", args)
        sys.exit(0)

    base_dir = osp.join("templates", args.experiment)
    client, client_model = create_client(models["idea"])

    with open_phase_log(run_dir, "ideate") as log:
        log_phase_header(log, "ideate", models["idea"])
        print_time()
        print(f"*ideate* model={models['idea']} endpoint={os.environ.get('OPENAI_BASE_URL','')}")

        ideas = generate_ideas(
            base_dir,
            client=client,
            model=client_model,
            skip_generation=args.skip_idea_generation,
            max_num_generations=args.num_ideas,
            num_reflections=NUM_REFLECTIONS,
        )

        out = ideas_path(run_dir)
        with open(out, "w") as f:
            json.dump(ideas, f, indent=4)

        log_phase_footer(log, [out])

    print(f"\n  Written: {out}  ({len(ideas)} ideas)")
    mark_phase_done(state, "ideate", models["idea"])
    save_state(run_dir, state)
    print_next_command("ideate", args)
    sys.exit(0)


# ── Phase: novelty ───────────────────────────────────────────────────────────

def run_novelty(args, models, run_dir):
    state = load_state(run_dir)
    if is_phase_done(state, "novelty") and not args.force:
        print("Phase 'novelty' already complete. Use --force to redo.")
        print_next_command("novelty", args)
        sys.exit(0)

    ip = ideas_path(run_dir)
    require_file(ip, "ideas.json (run --phase ideate first)")
    with open(ip) as f:
        ideas = json.load(f)

    base_dir = osp.join("templates", args.experiment)
    client, client_model = create_client(models["idea"])

    with open_phase_log(run_dir, "novelty") as log:
        log_phase_header(log, "novelty", models["idea"])
        print_time()
        print(f"*novelty* model={models['idea']} endpoint={os.environ.get('OPENAI_BASE_URL','')}")

        ideas = check_idea_novelty(
            ideas,
            base_dir=base_dir,
            client=client,
            model=client_model,
            engine=args.engine,
        )

        with open(ip, "w") as f:
            json.dump(ideas, f, indent=4)

        log_phase_footer(log, [ip])

    novel = [i for i in ideas if i.get("novel")]
    print(f"\n  Updated: {ip}  ({len(novel)}/{len(ideas)} novel)")
    mark_phase_done(state, "novelty", models["idea"])
    save_state(run_dir, state)
    print_next_command("novelty", args)
    sys.exit(0)


# ── Phase: experiment ────────────────────────────────────────────────────────

def run_experiment(args, models, run_dir):
    if args.idea_idx is None:
        print("ERROR: --idea-idx is required for the experiment phase.", file=sys.stderr)
        sys.exit(1)

    state = load_state(run_dir)
    idx = args.idea_idx

    if is_phase_done(state, "experiment", idx) and not args.force:
        print(f"Phase 'experiment' for idea {idx} already complete. Use --force to redo.")
        print_next_command("experiment", args, idx)
        sys.exit(0)

    ip = ideas_path(run_dir)
    require_file(ip, "ideas.json (run ideate + novelty first)")
    with open(ip) as f:
        ideas = json.load(f)

    if idx >= len(ideas):
        print(f"ERROR: --idea-idx {idx} out of range (only {len(ideas)} ideas).", file=sys.stderr)
        sys.exit(1)

    idea = ideas[idx]
    base_dir = osp.join("templates", args.experiment)
    folder = idea_folder(run_dir, idx, idea)

    # Set up idea folder idempotently
    if not osp.exists(folder):
        shutil.copytree(base_dir, folder, dirs_exist_ok=True)
        with open(osp.join(base_dir, "run_0", "final_info.json")) as f:
            baseline = json.load(f)
        if isinstance(baseline, dict):
            baseline = {k: v["means"] for k, v in baseline.items()}
        with open(osp.join(folder, "notes.txt"), "w") as f:
            f.write(f"# Title: {idea['Title']}\n")
            f.write(f"# Experiment description: {idea['Experiment']}\n")
            f.write(f"## Run 0: Baseline\n")
            f.write(f"Results: {baseline}\n")
            f.write(f"Description: Baseline results.\n")
    else:
        with open(osp.join(base_dir, "run_0", "final_info.json")) as f:
            baseline = json.load(f)
        if isinstance(baseline, dict):
            baseline = {k: v["means"] for k, v in baseline.items()}

    exp_file = osp.join(folder, "experiment.py")
    vis_file = osp.join(folder, "plot.py")
    notes    = osp.join(folder, "notes.txt")
    io = InputOutput(yes=True, chat_history_file=osp.join(folder, "aider.txt"))

    coders = {
        role: make_coder(models[role], [exp_file, vis_file, notes], io)
        for role in ("experiment", "fast", "fix", "architect")
    }

    with open_phase_log(run_dir, "experiment") as log:
        log_phase_header(log, "experiment", models["experiment"], idx)
        print_time()
        print(f"*experiment* idea={idx} ({idea['Name']}) model={models['experiment']} endpoint={os.environ.get('OPENAI_BASE_URL','')}")
        print(f"  folder: {folder}")

        success, stats = perform_experiments(idea, folder, coders, baseline)
        log.write(f"stats: {json.dumps(stats)}\n")
        if not success:
            log.write("FAILED\n")
            print(f"ERROR: experiments failed for idea {idx}.", file=sys.stderr)
            sys.exit(1)

        log_phase_footer(log, [folder])

    print(f"\n  Experiment complete: {folder}")
    mark_phase_done(state, "experiment", models["experiment"], idx)
    state["phase_meta"][_phase_key("experiment", idx)]["experiment_stats"] = stats
    save_state(run_dir, state)
    print_next_command("experiment", args, idx)
    sys.exit(0)


# ── Phase: writeup ───────────────────────────────────────────────────────────

def run_writeup(args, models, run_dir):
    if args.idea_idx is None:
        print("ERROR: --idea-idx is required for the writeup phase.", file=sys.stderr)
        sys.exit(1)

    if args.writeup == "latex" and not check_latex_dependencies():
        sys.exit(1)

    state = load_state(run_dir)
    idx = args.idea_idx

    if is_phase_done(state, "writeup", idx) and not args.force:
        print(f"Phase 'writeup' for idea {idx} already complete. Use --force to redo.")
        print_next_command("writeup", args, idx)
        sys.exit(0)

    ip = ideas_path(run_dir)
    require_file(ip, "ideas.json (run ideate + novelty first)")
    with open(ip) as f:
        ideas = json.load(f)

    idea = ideas[idx]
    folder = idea_folder(run_dir, idx, idea)
    require_file(folder, f"idea folder (run --phase experiment --idea-idx {idx} first)")

    exp_file     = osp.join(folder, "experiment.py")
    writeup_file = osp.join(folder, "latex", "template.tex")
    notes        = osp.join(folder, "notes.txt")
    io = InputOutput(yes=True, chat_history_file=osp.join(folder, "aider.txt"))
    coder = make_coder(models["writeup"], [exp_file, writeup_file, notes], io)
    client, client_model = create_client(models["writeup"])

    with open_phase_log(run_dir, "writeup") as log:
        log_phase_header(log, "writeup", models["writeup"], idx)
        print_time()
        print(f"*writeup* idea={idx} ({idea['Name']}) model={models['writeup']} endpoint={os.environ.get('OPENAI_BASE_URL','')}")

        perform_writeup(idea, folder, coder, client, client_model, engine=args.engine)

        pdf = osp.join(folder, f"{idea['Name']}.pdf")
        log_phase_footer(log, [pdf])

    print(f"\n  Writeup complete: {folder}")
    mark_phase_done(state, "writeup", models["writeup"], idx)
    save_state(run_dir, state)
    print_next_command("writeup", args, idx)
    sys.exit(0)


# ── Phase: review ────────────────────────────────────────────────────────────

def run_review(args, models, run_dir):
    if args.idea_idx is None:
        print("ERROR: --idea-idx is required for the review phase.", file=sys.stderr)
        sys.exit(1)

    state = load_state(run_dir)
    idx = args.idea_idx

    if is_phase_done(state, "review", idx) and not args.force:
        print(f"Phase 'review' for idea {idx} already complete. Use --force to redo.")
        print_next_command("review", args, idx)
        sys.exit(0)

    ip = ideas_path(run_dir)
    require_file(ip, "ideas.json")
    with open(ip) as f:
        ideas = json.load(f)

    idea = ideas[idx]
    folder = idea_folder(run_dir, idx, idea)
    pdf = osp.join(folder, f"{idea['Name']}.pdf")
    require_file(pdf, f"paper PDF (run --phase writeup --idea-idx {idx} first)")

    client, client_model = create_client(models["review"])

    with open_phase_log(run_dir, "review") as log:
        log_phase_header(log, "review", models["review"], idx)
        print_time()
        print(f"*review* idea={idx} ({idea['Name']}) model={models['review']} endpoint={os.environ.get('OPENAI_BASE_URL','')}")

        paper_text = load_paper(pdf)
        review = perform_review(
            paper_text,
            model=client_model,
            client=client,
            num_reflections=5,
            num_fs_examples=1,
            num_reviews_ensemble=5,
            temperature=0.1,
        )

        out = osp.join(folder, "review.json")
        with open(out, "w") as f:
            json.dump(review, f, indent=4)

        artifacts = [out]

        if args.improvement:
            exp_file     = osp.join(folder, "experiment.py")
            writeup_file = osp.join(folder, "latex", "template.tex")
            notes        = osp.join(folder, "notes.txt")
            io = InputOutput(yes=True, chat_history_file=osp.join(folder, "aider.txt"))
            coder = make_coder(models["writeup"], [exp_file, writeup_file, notes], io)
            perform_improvement(review, coder)
            improved_pdf = osp.join(folder, f"{idea['Name']}_improved.pdf")
            generate_latex(coder, folder, improved_pdf)
            paper_text2 = load_paper(improved_pdf)
            review2 = perform_review(
                paper_text2,
                model=client_model,
                client=client,
                num_reflections=5,
                num_fs_examples=1,
                num_reviews_ensemble=5,
                temperature=0.1,
            )
            out2 = osp.join(folder, "review_improved.json")
            with open(out2, "w") as f:
                json.dump(review2, f, indent=4)
            artifacts += [improved_pdf, out2]
            print(f"  Improved review: {out2}")

        log_phase_footer(log, artifacts)

    print(f"\n  Review written: {out}")
    mark_phase_done(state, "review", models["review"], idx)
    save_state(run_dir, state)
    print_next_command("review", args, idx)
    sys.exit(0)


# ── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_arguments()
    models = resolve_models(args)
    run_dir = args.run_dir
    os.makedirs(run_dir, exist_ok=True)

    dispatch = {
        "ideate":     run_ideate,
        "novelty":    run_novelty,
        "experiment": run_experiment,
        "writeup":    run_writeup,
        "review":     run_review,
    }
    dispatch[args.phase](args, models, run_dir)
