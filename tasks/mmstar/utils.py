"""MMStar — custom lmms-eval v0.2.0 task.

Ported from the official lmms-eval mmstar task and adapted to lmms-eval v0.2.0:
  (1) prompt-kwargs param renamed lmms_eval_specific_kwargs ->
      model_specific_prompt_kwargs (v0.2.0 naming) + None-guard (the upstream
      version crashes if kwargs are not passed);
  (2) dropped the unused `generate_submission_file` import (newer-API dependency).
Logic (exact_match / per-category aggregation) is otherwise verbatim upstream.

Registered via `--include_path tasks`.

Dataset: Lin-Chen/MMStar, split 'val' = 1500 vision-indispensable MC samples,
6 categories x 3 l2-axes (human-curated, minimal language-prior shortcut).
Metric: per-category + average exact-match accuracy (option letter). No GPT.
"""

from collections import defaultdict

from loguru import logger as eval_logger

eval_type_dict = {
    "coarse perception": ["image scene and topic", "image style & quality", "image emotion"],
    "fine-grained perception": ["object counting", "recognition", "localization"],
    "instance reasoning": ["single-instance reasoning", "cross-instance attribute reasoning", "cross-instance relation reasoning"],
    "logical reasoning": ["code & sequence reasoning", "diagram reasoning", "common reasoning"],
    "science & technology": ["biology & chemistry & physics", "electronics & energy & mechanical eng.", "geography & earth science & agriculture"],
    "math": ["geometry", "numeric commonsense and calculation", "statistical reasoning"],
}

replace_prompt = " Please answer yes or no."


def mmstar_doc_to_visual(doc):
    return [doc["image"].convert("RGB")]


def mmstar_doc_to_text(doc, model_specific_prompt_kwargs=None):
    if model_specific_prompt_kwargs is None:
        model_specific_prompt_kwargs = {}
    question = doc["question"].strip()
    if model_specific_prompt_kwargs.get("pre_prompt"):
        question = question.replace(replace_prompt, "")
        question = f"{model_specific_prompt_kwargs['pre_prompt']}{question}"
    if model_specific_prompt_kwargs.get("post_prompt"):
        question = question.replace(replace_prompt, "")
        question = f"{question}{model_specific_prompt_kwargs['post_prompt']}"
    return question


def exact_match(pred, gt):
    """Brought from MMStar"""
    answer = gt.lower().replace("\n", " ").strip()
    predict = pred.lower().replace("\n", " ").strip()
    try:
        if answer == predict[0]:
            return 1.0
        elif predict[0] == "(" and answer == predict[1]:
            return 1.0
        elif predict[0:7] == "option " and answer == predict[7]:
            return 1.0
        elif predict[0:14] == "the answer is " and answer == predict[14]:
            return 1.0
    except Exception:
        return 0.0
    return 0.0


def mmstar_process_results(doc, results):
    pred = results[0]
    gt = doc["answer"]
    score = exact_match(pred, gt)
    category = doc["category"]
    l2_category = doc["l2_category"]
    return {
        category: {"question_id": doc["index"], "l2_category": l2_category, "score": score},
        "average": {"question_id": doc["index"], "l2_category": l2_category, "score": score},
    }


def mmstar_aggregate_results(results):
    l2_category_scores = defaultdict(list)
    for result in results:
        l2_category_scores[result["l2_category"]].append(result["score"])
    l2_category_avg_score = {}
    for l2_category, scores in l2_category_scores.items():
        avg = sum(scores) / len(scores)
        l2_category_avg_score[l2_category] = avg
        eval_logger.info(f"{l2_category}: {avg:.2f}")
    return sum(l2_category_avg_score.values()) / len(l2_category_avg_score)
