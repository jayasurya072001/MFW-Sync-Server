import json
from typing import Dict, List, Callable, Union

# Strategy handlers
def strategy_add_scores(
    preds: Dict[str, float],
    tags: List[str],
    output: str,
    threshold: float = 0.5,
    min_individual_score: float = 0.25
) -> Union[str, None]:
    if not all(preds.get(tag, 0) >= min_individual_score for tag in tags):
        # print("Not matched")
        return None
    score_sum = sum(preds.get(tag, 0) for tag in tags)
    return output if score_sum >= threshold else None

def strategy_use_dominant(
    preds: Dict[str, float],
    tags: List[str],
    output: str,
    threshold: float = 0.5,
    min_individual_score: float = 0.25,
    **kwargs
) -> Union[str, None]:
    # Only proceed if ALL tags meet the min_individual_score
    if any(preds.get(tag, 0) < min_individual_score for tag in tags):
        # print(f"[Fallback Triggered] Not all tags passed min_individual_score ({min_individual_score})")
        return strategy_fallback(preds, threshold=threshold)
    
    # Now find dominant tag
    dominant_tag = max(tags, key=lambda tag: preds.get(tag, 0))
    dominant_score = preds.get(dominant_tag, 0)

    if dominant_score >= threshold:
        return output
    else:
        # print(f"[Fallback Triggered] Dominant tag '{dominant_tag}' score {dominant_score} < threshold {threshold}")
        return strategy_fallback(preds, threshold=threshold)

def strategy_add_and_threshold(
    preds: Dict[str, float],
    tags: List[str],
    output: str,
    threshold: float = 0.5,
    minimum_threshold: float = 0.25,
    **kwargs
) -> Union[List[str], None]:
    scores = {tag: preds.get(tag, 0) for tag in tags}
    above_50 = [tag for tag, score in scores.items() if score >= 0.5]
    above_min = [tag for tag, score in scores.items() if minimum_threshold <= score < 0.5]

    if len(above_50) == 2:
        return list(scores.keys())
    elif len(above_50) == 1:
        return above_50
    elif len(above_min) == 2:
        if sum(scores.values()) >= threshold:
            return [output]
        else:
            return []
    else:
        return []


def strategy_fallback(preds: Dict[str, float], threshold: float = 0.5) -> List[str]:
    yes_tags = {k: v for k, v in preds.items() if k.startswith("yes") and v >= threshold}
    na_tags = {k: v for k, v in preds.items() if k.startswith("na") and v >= threshold}
    if yes_tags and na_tags:
        # chosen = list(yes_tags.keys()) if max(yes_tags.values()) >= max(na_tags.values()) else list(na_tags.keys())
        # print(f"[Fallback] Returning (based on dominance): {chosen}")
        return list(yes_tags.keys()) if max(yes_tags.values()) >= max(na_tags.values()) else list(na_tags.keys())
    return list(yes_tags.keys()) if yes_tags else list(na_tags.keys())


# Strategy dispatcher
STRATEGY_FUNCTIONS: Dict[str, Callable] = {
    'add_scores': strategy_add_scores,
    'add_and_threshold': strategy_add_and_threshold,
    'use_dominant': strategy_use_dominant,
    'fallback': strategy_fallback
}

# # Load strategy map from JSON
# def load_strategy_map(json_path: str) -> Dict[str, Dict[str, str]]:
#     with open(json_path, 'r') as f:
#         return json.load(f)

# Apply strategies
def apply_strategy(preds: Dict[str, float], strategy_map: Dict[str, Dict[str, str]], threshold: float = 0.5) -> List[str]:
    pred_tags = set(preds.keys())
    selected_outputs = set()
    strategy_applied = False

    for key_str, value in strategy_map.items():
        tags = json.loads(key_str)
        if all(tag in pred_tags for tag in tags):
            strategy = value.get("strategy")
            output = value.get("output")
            strat_threshold = value.get("threshold", threshold)
            min_score = value.get("minimum_threshold", 0.25)
            handler = STRATEGY_FUNCTIONS.get(strategy)
            # print(handler)
            if handler:
                result = handler(preds, tags, output=output, threshold=strat_threshold, min_individual_score=min_score)
                # print("result ",result)
                if result:
                    strategy_applied = True
                    if isinstance(result, list):
                        selected_outputs.update(result)
                    else:
                        selected_outputs.add(result)
    if not strategy_applied:
        # No strategy matched — use fallback
        # print("No Strategy")
        fallback_result = strategy_fallback(preds, threshold)
        selected_outputs.update(fallback_result)
    high_confidence = [tag for tag, score in preds.items() if score >= 0.65]
    selected_outputs.update(high_confidence)

    return list(selected_outputs)


# predictions = {'yes_negligee/female_night_gowns': 0.724, 'yes_bra': 0.4063, 'yes_cleavage/medium_and_large': 0.3098, 'yes_breast/downblouse': 0.2411, 'yes_cleavage/flat-small': 0.1918}
# strategy_map = load_strategy_map("strategy_map.json")

# result = apply_strategy(predictions, strategy_map)
# print(result)

