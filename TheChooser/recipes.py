# TheChooser/recipes.py
# Extracted prompts for Idea Generation, Reviewing, and Code Repair.

IDEA_GEN_SYSTEM = "You are a creative AI researcher."

IDEA_FIRST_PROMPT = """{task_description}
<experiment.py>
{code}
</experiment.py>

Here are the ideas that you have already generated:

'''
{prev_ideas_string}
'''

Come up with the next impactful and creative idea for research experiments and directions you can feasibly investigate with the code provided.
Note that you will not have access to any additional resources or datasets.
Make sure any idea is not overfit the specific training dataset or model, and has wider significance.

Respond in the following format:

THOUGHT:
<THOUGHT>

NEW IDEA JSON:
```json
<JSON>
```

In <THOUGHT>, first briefly discuss your intuitions and motivations for the idea. Detail your high-level plan, necessary design choices and ideal outcomes of the experiments. Justify how the idea is different from the existing ones.

In <JSON>, provide the new idea in JSON format with the following fields:
- "Name": A shortened descriptor of the idea. Lowercase, no spaces, underscores allowed.
- "Title": A title for the idea, will be used for the report writing.
- "Experiment": An outline of the implementation. E.g. which functions need to be added or modified, how results will be obtained, ...
- "Interestingness": A rating from 1 to 10 (lowest to highest).
- "Feasibility": A rating from 1 to 10 (lowest to highest).
- "Novelty": A rating from 1 to 10 (lowest to highest).
"""

IDEA_REFLECTION_PROMPT = """Round {current_round}/{num_reflections}.
In your thoughts, first carefully consider the quality, novelty, and feasibility of the idea you just created.
Include any other factors that you think are important in evaluating the idea.
Ensure the idea is clear and concise, and the JSON is the correct format.
Do not make things overly complicated.
In the next attempt, try and refine and improve your idea.
Stick to the spirit of the original idea unless there are glaring issues.

Respond in the same format as before:
THOUGHT:
<THOUGHT>

NEW IDEA JSON:
```json
<JSON>
```

If there is nothing to improve, simply repeat the previous JSON EXACTLY after the thought and include "I am done" at the end of the thoughts but before the JSON.
ONLY INCLUDE "I am done" IF YOU ARE MAKING NO MORE CHANGES."""

REVIEWER_SYSTEM_PROMPT = "You are an AI researcher who is reviewing a paper that was submitted to a prestigious ML venue. Be critical and cautious in your decision. If a paper is bad or you are unsure, give it bad scores and reject it."

NEURIPS_FORM = """
## Review Form
Below is a description of the questions you will be asked on the review form for each paper and some guidelines on what to consider when answering these questions.

1. Summary: Briefly summarize the paper and its contributions.
2. Strengths and Weaknesses: Assessment of Originality, Quality, Clarity, Significance.
3. Questions: Questions and suggestions for the authors.
4. Limitations: Address limitations and potential negative societal impact.
5. Soundness: Rating 1-4.
6. Presentation: Rating 1-4.
7. Contribution: Rating 1-4.
8. Overall: Rating 1-10.
9. Confidence: Rating 1-5.
"""

REVIEW_TEMPLATE_INSTRUCTIONS = """
Respond in the following format:

THOUGHT:
<THOUGHT>

REVIEW JSON:
```json
<JSON>
```

In <THOUGHT>, first briefly discuss your intuitions and reasoning for the evaluation.
In <JSON>, provide the review in JSON format with fields: Summary, Strengths, Weaknesses, Originality, Quality, Clarity, Significance, Questions, Limitations, Ethical Concerns, Soundness, Presentation, Contribution, Overall, Confidence, Decision.
"""

CODE_REPAIR_PROMPT = """Your goal is to implement the following idea: {title}.
The proposed experiment is as follows: {idea}.

After you complete each change, we will evaluate the results.
If it fails, you must provide a fix."""

LINEAR_FIX_PROMPT = "The previous implementation failed. Error log:\n{error_log}\n\nPlease provide a linear fix. Only provide the corrected lines or a minimal diff."

ARCHITECT_PROMPT = "Original Goal: {idea}. Current Script is failing repeatedly. Error Log: {error_log}. Is the foundation fundamentally flawed? Respond 'RESTART' if we should start over, or 'CONTINUE' if we should keep trying to fix it."
