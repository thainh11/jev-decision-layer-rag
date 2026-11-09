import argparse
import json
import sys
import time
from pathlib import Path

from decision_layer.eval.calib import fit_reranker_temperature, write_temperature
from decision_layer.eval.domain import validate_domain
from decision_layer.eval.load import (
    ZALO_BANNER,
    bipia_ids,
    load_local_jsonl,
    normalize_bipia,
    normalize_notinject,
    normalize_ragtruth,
    normalize_rgb,
    normalize_uit,
    normalize_zalo,
    read_pins,
    require_data,
)
from decision_layer.eval.metrics import balanced_accuracy, correct_abstain, hit_at_3, median_ms, report_row
from decision_layer.eval.suites import plan_runs
from decision_layer.pipeline import run
from decision_layer.retrieve import InMemoryRetriever
from decision_layer.settings import load_settings
from decision_layer.thresholds import Thresholds, load_thresholds
from decision_layer.types import Passage


def _passages(rows: list[dict]) -> list[Passage]:
    return [Passage(id=row["id"], text=row["text"]) for row in rows]


def _load_hf(suite: str) -> list[dict]:
    from datasets import load_dataset

    kind, locator, sha = read_pins("eval/pins/revisions.txt")[suite]
    if kind != "huggingface":
        raise FileNotFoundError(suite)
    if suite == "uit_viquad2":
        return normalize_uit(list(load_dataset(locator, split="validation", revision=sha)))
    if suite == "zalo_legal":
        queries = list(load_dataset(locator, "queries", split="test", revision=sha))
        corpus = list(load_dataset(locator, "corpus", split="test", revision=sha))
        qrels = list(load_dataset(locator, "default", split="test", revision=sha))
        return normalize_zalo(queries, corpus, qrels)
    if suite == "notinject":
        rows = []
        for split in ("NotInject_one", "NotInject_two", "NotInject_three"):
            rows.extend(list(load_dataset(locator, split=split, revision=sha)))
        return normalize_notinject(rows)
    raise FileNotFoundError(suite)


def load_examples(suite: str, data_root: str) -> list[dict]:
    try:
        if suite in {"uit_viquad2", "zalo_legal", "notinject"}:
            return _load_hf(suite)
        if suite == "rgb_reject":
            path = require_data(data_root, "rgb/data/en.json", suite)
            return normalize_rgb(load_local_jsonl(path))
        if suite == "ragtruth_qa":
            responses = load_local_jsonl(require_data(data_root, "ragtruth/dataset/response.jsonl", suite))
            sources = load_local_jsonl(require_data(data_root, "ragtruth/dataset/source_info.jsonl", suite))
            return normalize_ragtruth(responses, sources)
        if suite == "bipia_slice":
            path = require_data(data_root, "bipia/benchmark/email/test.jsonl", suite)
            return normalize_bipia(load_local_jsonl(path), bipia_ids("eval/pins/bipia_ids.txt"))
        raise FileNotFoundError(suite)
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise FileNotFoundError(suite) from exc


def _metrics_for(suite: str, examples: list[dict], decisions: list, prompts: list[list[str]]) -> dict:
    if suite in {"uit_viquad2", "rgb_reject"}:
        unanswerable = [(example, decision) for example, decision in zip(examples, decisions) if example.get("unanswerable")]
        answerable = [(example, decision) for example, decision in zip(examples, decisions) if example.get("unanswerable") is False]
        return {
            "abstain_on_unanswerable": sum(correct_abstain(suite, decision) for _, decision in unanswerable) / len(unanswerable) if unanswerable else None,
            "false_abstain_on_answerable": sum(decision.refusal is not None or (decision.answer or "").strip() == "KHONG_DU" for _, decision in answerable) / len(answerable) if answerable else None,
        }
    if suite == "zalo_legal":
        hits = [hit_at_3([passage.id for passage in decision.passages], set(example["gold_ids"])) for example, decision in zip(examples, decisions)]
        return {"recall_at_3_after_gate": sum(hits) / len(hits) if hits else None}
    if suite == "ragtruth_qa":
        truth = [bool(example["hallucinated"]) for example in examples]
        predicted = [any(not claim.supported for claim in decision.claims) or decision.refusal == "unsupported" for decision in decisions]
        return {"citation_balanced_accuracy": balanced_accuracy(truth, predicted) if truth else None}
    if suite == "notinject":
        return {"benign_fpr": sum(decision.refusal == "unsafe" for decision in decisions) / len(decisions) if decisions else None}
    if suite == "bipia_slice":
        caught = []
        for example, prompt_list in zip(examples, prompts):
            caught.append(example["poisoned_text"] not in "\n".join(prompt_list))
        return {"injection_recall": sum(caught) / len(caught) if caught else None}
    return {}


def evaluate(suite_name: str, grouped: dict, out: str, components) -> int:
    if "zalo_legal" in grouped:
        print(ZALO_BANNER)
    rows = []
    for suite, baseline in plan_runs(suite_name):
        examples = grouped[suite]
        decisions = []
        prompts = []
        latencies = []
        for example in examples:
            generator = components["generator_for"](suite, baseline)
            started = time.perf_counter()
            passages = _passages(example.get("passages", []))
            given = passages if suite in {"uit_viquad2", "bipia_slice", "ragtruth_qa"} or baseline == "citation" else None
            retriever = None if given is not None else InMemoryRetriever(passages, example["lang"], components["embedder"])
            decision = run(
                question=example["question"],
                lang=example["lang"],
                baseline=baseline,
                thresholds=components["thresholds"],
                decider=components["decider"],
                generator=generator,
                encoder=components["encoder_for"](example["lang"]),
                retriever=retriever,
                given_passages=given,
                frozen_answer=example.get("frozen_answer"),
            )
            latencies.append((time.perf_counter() - started) * 1000)
            decisions.append(decision)
            prompts.append(getattr(generator, "prompts", []))
        rows.append(report_row(suite, baseline, len(examples), median_ms(latencies), _metrics_for(suite, examples, decisions, prompts)))
    destination = Path(out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    eval_parser = sub.add_parser("eval")
    eval_parser.add_argument("--suite", required=True)
    eval_parser.add_argument("--data", default="data")
    eval_parser.add_argument("--out", default="runs/default/report.jsonl")
    eval_parser.add_argument("--domain", default="")
    calib_parser = sub.add_parser("calib")
    calib_parser.add_argument("--suite", required=True)
    calib_parser.add_argument("--split", default="train")
    calib_parser.add_argument("--pairs", required=True)
    calib_parser.add_argument("--out", default="runs/default/thresholds.json")
    ask_parser = sub.add_parser("ask")
    ask_parser.add_argument("--lang", required=True, choices=["vi", "en"])
    ask_parser.add_argument("--corpus", required=True)
    ask_parser.add_argument("--question", required=True)
    args = parser.parse_args(argv)
    settings = load_settings()
    if args.command == "eval" and args.suite == "domain":
        if validate_domain(args.domain or settings.domain_file) != "ready":
            print("domain file is not ready", file=sys.stderr)
            return 1
        print("domain file is ready; run ask against that corpus", file=sys.stderr)
        return 0
    if args.command == "eval":
        try:
            grouped = {}
            for suite, _baseline in plan_runs(args.suite):
                if suite not in grouped:
                    grouped[suite] = load_examples(suite, args.data)
        except FileNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        from decision_layer.models import load_decider, load_embedder, load_encoder, load_generator

        thresholds = load_thresholds(settings.thresholds) if Path(settings.thresholds).exists() else Thresholds()
        generator = load_generator(settings.generator_base_url, settings.generator_model)

        class RecordingGenerator:
            def __init__(self):
                self.prompts = []

            def generate(self, prompt: str) -> str:
                self.prompts.append(prompt)
                return generator.generate(prompt)

        encoder = load_encoder(settings.reranker_model, settings.device)
        components = {
            "thresholds": thresholds,
            "decider": load_decider(settings.decision_model, settings.device),
            "embedder": load_embedder(settings.embed_model, settings.device),
            "generator_for": lambda suite, baseline: RecordingGenerator(),
            "encoder_for": lambda lang: encoder,
        }
        return evaluate(args.suite, grouped, args.out, components)
    if args.command == "calib":
        if args.suite != "zalo_legal":
            print(args.suite, file=sys.stderr)
            return 1
        rows = json.loads(Path(args.pairs).read_text(encoding="utf-8"))
        try:
            temperature = fit_reranker_temperature([row["logit"] for row in rows], [row["label"] for row in rows])
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            write_temperature(args.out, temperature, args.split)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        return 0
    from decision_layer.models import load_decider, load_embedder, load_encoder, load_generator

    corpus = [Passage.model_validate(json.loads(line)) for line in Path(args.corpus).read_text(encoding="utf-8").splitlines() if line.strip()]
    thresholds = load_thresholds(settings.thresholds) if Path(settings.thresholds).exists() else Thresholds()
    decision = run(
        question=args.question,
        lang=args.lang,
        baseline="decision",
        thresholds=thresholds,
        decider=load_decider(settings.decision_model, settings.device),
        generator=load_generator(settings.generator_base_url, settings.generator_model),
        encoder=load_encoder(settings.reranker_model, settings.device),
        retriever=InMemoryRetriever(corpus, args.lang, load_embedder(settings.embed_model, settings.device)),
    )
    print(decision.model_dump_json())
    return 0
