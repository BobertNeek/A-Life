"""Run the published saved-life card on a resident physical Workbench as detached research."""
import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path

from run_hot_weight_workbench_capacity import Client, daemon, sha256

CARD_SHA256 = "8544f30571929b83198c206dd6a94ac97feac7db055784647f1014fae59e3129"

def load_card(path):
    if sha256(path) != CARD_SHA256:
        raise ValueError("The disclosed-29 rubric bytes differ from the published digest.")
    return json.loads(path.read_bytes())["cases"]

def room_specs(cases):
    rooms = []
    for name, case in cases.items():
        scenario = case["scenario"]
        task = scenario["navigation_task"]
        setup = (dict(kind="navigation_task", task=task) if task else
                 dict(kind="published_opening", case=name))
        rooms.append(dict(room_id=name, setup=setup,
                          assertions=[dict(kind="require_alive_at_end")]))
    return rooms

def horizon_groups(cases):
    groups = defaultdict(list)
    for name, case in cases.items():
        scenario = case["scenario"]
        groups[case["decisions"], scenario["world_tick_limit"]].append(name)
    return dict(sorted(groups.items()))

def opening_differences(cases, capture):
    observed = capture["published_openings"]
    return [key for key, case in cases.items()
            if case["scenario"]["exact_released_visible_opening"] != observed.get(key)]

def case_feedback(case, row):
    name = row["room_id"]
    scenario = case["scenario"]
    traces = row["decision_traces"]
    if len(traces) != case["decisions"] or row["world_ticks_executed"] != len(traces):
        raise ValueError(f"{name} did not reach its declared horizon")
    hearing = scenario["authentic_player_tokens_per_cut"] or [[] for _ in traces]
    if [t["heard_player_tokens"] for t in traces] != hearing:
        raise ValueError(f"{name} received different Player input")
    nav = row["navigation_outcome"]
    opening = scenario["exact_released_visible_opening"] or {}
    food = nav["target_entity_id"] if nav else (opening.get("food") or {}).get("id")
    target = next((f for f in row["food_outcomes"] if f["target_entity_id"] == str(food)), {})
    vocal = row["creature_utterances"]
    if any(not u["paid"] for u in vocal):
        raise ValueError(f"{name} reported a creature utterance without paid execution")
    passed = {}
    for atom in case["atoms"]:
        if atom.endswith((":intake", ":safe-intake")):
            if "paid_meal_ticks" not in target:
                raise ValueError(f"{name} is missing native custody and meal timing")
            acquired = target["first_ownership_tick"]
            yes = acquired is not None and any(int(acquired) <= int(t) for t in target["paid_meal_ticks"])
        elif atom == "maze:formal":
            yes = nav["first_traversal_tick"] is not None and not nav["maze_route_invalid"]
        elif atom == "care:alive":
            yes = row["alive_at_end"] and opening["hazard"]["contact"]
        elif atom == "receptive:first-signed":
            motion = traces[1]["movement"] or {}
            action = 102 if "retreat" in name else 101
            entity = opening["food" if name.endswith("food") else "toy"]["id"]
            yes = (motion.get("primitive") == action and motion.get("entity") == str(entity)
                   and motion["range_change"] * (1 if action == 102 else -1) > 0)
        elif atom == "grounded_expression:grounded-food":
            yes = any(u["token_ids"] == [1] and u["approaching_food"] == str(food) for u in vocal)
        elif atom == "grounded_expression:quiet-without-food":
            yes = not vocal
        else:
            raise ValueError(f"Unknown published scoring atom {atom}")
        passed[atom] = bool(yes)
    earned = sum((Fraction(*case["atoms"][atom]) for atom in passed if passed[atom]), Fraction())
    return dict(case=name, domain=case["lesson"], atoms=passed, earned=[earned.numerator,earned.denominator],
                decisions=len(traces), alive=row["alive_at_end"], pickups=row["paid_pickups"],
                meals=target.get("nourished_meal_events",0), paid_utterances=len(vocal))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("binary","checkpoint","card","output"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--recipe", type=Path)
    parser.add_argument("--biochemical-atp", action="store_true",
                        help="Use the saved creature's biochemical ATP budget on each awake tick.")
    args = parser.parse_args()
    cases = load_card(args.card)
    args.output.mkdir(parents=True,exist_ok=False)
    source_hash = sha256(args.checkpoint)
    with daemon(args.binary.resolve(), args.output, "card") as proc:
        c = Client(proc,args.output,"card")
        source = c.call("load_checkpoint",checkpoint_path=str(args.checkpoint.resolve()),
                        max_parallel_slots=len(cases),max_vram_snapshot_cache_bytes="536870912")
        if source["source_sha256"] != source_hash:
            raise ValueError("Workbench source identity differs")
        budget = {"biochemical_atp": True} if args.biochemical_atp else {}
        cut = c.call("capture_cut",cut_id="card",suite=room_specs(cases),controlled_gpu_time_ns="0",**budget)
        if bool(cut.get("biochemical_atp", False)) != args.biochemical_atp:
            raise ValueError("Workbench cut used a different ATP policy")
        differences = opening_differences(cases,cut)
        report = dict(qualification="detached physical Workbench research",binary_sha256=sha256(args.binary),
                      card_sha256=CARD_SHA256,source_sha256=source_hash,hardware=source["hardware"],
                      biochemical_atp=args.biochemical_atp,opening_differences=differences,arms={})
        if differences:
            raise ValueError(f"Published scene opening mismatch in {differences}")
        prior = {}
        for name in (["A","A-repeat","edited"] if args.recipe else ["A","A-repeat"]):
            if name == "edited":
                recipe=json.loads(args.recipe.read_bytes())
                if recipe["source_sha256"] != source_hash or recipe["base_phenotype_hash"] != source["base_phenotype_hash"]:
                    raise ValueError("Recipe has a different base")
                c.call("patch_weights",expected_revision="0",scope=recipe["scope"],edits=recipe["edits"],
                       v11_dendritic_branches=recipe["v11_dendritic_branches"],guardrails=recipe["guardrails"])
            arm = {}
            for (decisions,ticks),keys in horizon_groups(cases).items():
                result=c.call("evaluate",cut_id="card",room_ids=keys,plasticity_mode="active",
                              max_decisions=decisions,max_world_ticks=ticks,controlled_gpu_time_ns="0",
                              include_decision_traces=True)
                if {r["room_id"] for r in result["rooms"]} != set(keys):
                    raise ValueError("Workbench returned an incomplete room group")
                for row in result["rooms"]:
                    key=row["room_id"]
                    digest=hashlib.sha256(json.dumps(row,sort_keys=True,separators=(",",":")).encode()).hexdigest()
                    if name=="A-repeat" and prior[key]!=digest:
                        raise ValueError(f"Rewound baseline diverged in {key}")
                    if name=="A": prior[key]=digest
                    arm[key]=case_feedback(cases[key],row)
            report["arms"][name]=arm
            (args.output/"detached-card.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    if sha256(args.checkpoint)!=source_hash:
        raise ValueError("Source checkpoint changed")

if __name__=="__main__":
    main()
