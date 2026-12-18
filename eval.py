"""Evaluation benchmark for the Explainable Grammar & Writing Coach pipeline."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pipeline import analyze_text, load_resources

BASE_DIR = Path(__file__).resolve().parent
SUMMARY_PATH = BASE_DIR / "eval_summary.json"
CHART_PATH = BASE_DIR / "error_distribution.png"

# 40 realistic sentences covering tense, SVA, determiners, prepositions, spelling, and punctuation.
EVAL_DATASET: list[dict[str, str]] = [
    # --- Tense ---
    {
        "category": "tense",
        "source": "yesterday i will go college",
        "expected": "Yesterday I went to college.",
    },
    {
        "category": "tense",
        "source": "Last week she will buy a phone.",
        "expected": "Last week she bought a phone.",
    },
    {
        "category": "tense",
        "source": "Yesterday I go to the store to buy milk.",
        "expected": "Yesterday I went to the store to buy milk.",
    },
    {
        "category": "tense",
        "source": "Two days ago he goes to work early.",
        "expected": "Two days ago he went to work early.",
    },
    {
        "category": "tense",
        "source": "Last night they are very tired after the trip.",
        "expected": "Last night they were very tired after the trip.",
    },
    {
        "category": "tense",
        "source": "Last month we see a great movie together.",
        "expected": "Last month we saw a great movie together.",
    },
    {
        "category": "tense",
        "source": "Yesterday she does not finish her homework.",
        "expected": "Yesterday she did not finish her homework.",
    },
    # --- Subject-Verb Agreement ---
    {
        "category": "sva",
        "source": "He go to school every morning.",
        "expected": "He goes to school every morning.",
    },
    {
        "category": "sva",
        "source": "She have two brothers and one sister.",
        "expected": "She has two brothers and one sister.",
    },
    {
        "category": "sva",
        "source": "The dogs barks loudly at strangers.",
        "expected": "The dogs bark loudly at strangers.",
    },
    {
        "category": "sva",
        "source": "Each of the students have a laptop.",
        "expected": "Each of the students has a laptop.",
    },
    {
        "category": "sva",
        "source": "Everyone in the room are waiting for the announcement.",
        "expected": "Everyone in the room is waiting for the announcement.",
    },
    {
        "category": "sva",
        "source": "My brother and sister lives in Chicago.",
        "expected": "My brother and sister live in Chicago.",
    },
    {
        "category": "sva",
        "source": "The quality of these apples are very good.",
        "expected": "The quality of these apples is very good.",
    },
    # --- Determiners ---
    {
        "category": "determiner",
        "source": "She adopted a orange cat from the shelter.",
        "expected": "She adopted an orange cat from the shelter.",
    },
    {
        "category": "determiner",
        "source": "He is an honest person who works at a university.",
        "expected": "He is an honest person who works at a university.",
    },
    {
        "category": "determiner",
        "source": "I bought new laptop yesterday.",
        "expected": "I bought a new laptop yesterday.",
    },
    {
        "category": "determiner",
        "source": "She gave me a good advice about the interview.",
        "expected": "She gave me good advice about the interview.",
    },
    {
        "category": "determiner",
        "source": "We went to park near my house.",
        "expected": "We went to the park near my house.",
    },
    {
        "category": "determiner",
        "source": "These book on the table belongs to me.",
        "expected": "This book on the table belongs to me.",
    },
    {
        "category": "determiner",
        "source": "He waited for a hour before the train arrived.",
        "expected": "He waited for an hour before the train arrived.",
    },
    # --- Prepositions ---
    {
        "category": "preposition",
        "source": "We need to discuss about the project deadline.",
        "expected": "We need to discuss the project deadline.",
    },
    {
        "category": "preposition",
        "source": "She is very interested on machine learning.",
        "expected": "She is very interested in machine learning.",
    },
    {
        "category": "preposition",
        "source": "I like to listen music while studying.",
        "expected": "I like to listen to music while studying.",
    },
    {
        "category": "preposition",
        "source": "They arrived to the airport two hours early.",
        "expected": "They arrived at the airport two hours early.",
    },
    {
        "category": "preposition",
        "source": "He is good in solving math puzzles.",
        "expected": "He is good at solving math puzzles.",
    },
    {
        "category": "preposition",
        "source": "Our plan depends of the weather tomorrow.",
        "expected": "Our plan depends on the weather tomorrow.",
    },
    # --- Spelling ---
    {
        "category": "spelling",
        "source": "She will recieve the award on Friday.",
        "expected": "She will receive the award on Friday.",
    },
    {
        "category": "spelling",
        "source": "I will definately call you tonight.",
        "expected": "I will definitely call you tonight.",
    },
    {
        "category": "spelling",
        "source": "Please seperate the files into two folders.",
        "expected": "Please separate the files into two folders.",
    },
    {
        "category": "spelling",
        "source": "Her presentation was really excellant.",
        "expected": "Her presentation was really excellent.",
    },
    {
        "category": "spelling",
        "source": "We should protect the enviroment for future generations.",
        "expected": "We should protect the environment for future generations.",
    },
    {
        "category": "spelling",
        "source": "The meeting occured earlier than expected.",
        "expected": "The meeting occurred earlier than expected.",
    },
    # --- Punctuation & Mechanics ---
    {
        "category": "punctuation",
        "source": "Its a great day for a walk in the park.",
        "expected": "It's a great day for a walk in the park.",
    },
    {
        "category": "punctuation",
        "source": "However the results were better than we expected.",
        "expected": "However, the results were better than we expected.",
    },
    {
        "category": "punctuation",
        "source": "She likes coffee but her brother prefers tea.",
        "expected": "She likes coffee, but her brother prefers tea.",
    },
    {
        "category": "punctuation",
        "source": "What time does the library close today",
        "expected": "What time does the library close today?",
    },
    {
        "category": "punctuation",
        "source": "the students finished their assignment on time",
        "expected": "The students finished their assignment on time.",
    },
    {
        "category": "punctuation",
        "source": "I need to buy apples bananas and oranges.",
        "expected": "I need to buy apples, bananas, and oranges.",
    },
    {
        "category": "punctuation",
        "source": "Dont forget to bring your notebook tomorrow.",
        "expected": "Don't forget to bring your notebook tomorrow.",
    },
]


def _edit_keys(edits: list[Any]) -> Counter[tuple[int, int, str]]:
    """Convert EditRecord or ERRANT Edit objects into span+replacement keys."""
    return Counter(
        (e.o_start, e.o_end, getattr(e, "corrected", getattr(e, "c_str", "")))
        for e in edits
    )


def save_error_chart(tag_rows: list[dict[str, Any]], output_path: Path) -> None:
    """Render and save a horizontal bar chart of ERRANT tag distribution."""
    if not tag_rows:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No edits detected", ha="center", va="center")
        ax.axis("off")
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return

    ordered = list(reversed(tag_rows))
    tags = [row["tag"] for row in ordered]
    counts = [row["count"] for row in ordered]
    pcts = [row["percentage"] for row in ordered]

    fig_height = max(4.5, 0.42 * len(tags) + 1.5)
    fig, ax = plt.subplots(figsize=(10, fig_height))
    bars = ax.barh(tags, counts, color="#2563eb", edgecolor="#1e40af")

    max_count = max(counts)
    ax.set_xlim(0, max_count * 1.28)
    ax.set_xlabel("Detected Edit Count")
    ax.set_title("ERRANT Error Tag Distribution Across Evaluation Set")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    for bar, count, pct in zip(bars, counts, pcts):
        ax.text(
            bar.get_width() + max_count * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{count} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_evaluation() -> dict[str, Any]:
    """Run pipeline.py across EVAL_DATASET, save summary + chart, and return metrics."""
    load_start = time.perf_counter()
    resources = load_resources()
    model_load_sec = time.perf_counter() - load_start

    tag_counter: Counter[str] = Counter()
    total_tp = 0
    total_fp = 0
    total_fn = 0
    exact_matches = 0
    total_inference_sec = 0.0
    per_sentence: list[dict[str, Any]] = []

    for idx, item in enumerate(EVAL_DATASET, start=1):
        source = item["source"]
        expected = item["expected"]

        t0 = time.perf_counter()
        result = analyze_text(source, resources)
        elapsed = time.perf_counter() - t0
        total_inference_sec += elapsed

        predicted = result["corrected_text"].strip()
        pred_edits = result["edits"]

        orig_parsed = resources.annotator.parse(source.strip())
        gold_parsed = resources.annotator.parse(expected.strip())
        gold_edits = [
            e for e in resources.annotator.annotate(orig_parsed, gold_parsed) if e.type != "noop"
        ]

        pred_keys = _edit_keys(pred_edits)
        gold_keys = _edit_keys(gold_edits)
        matched = pred_keys & gold_keys

        tp = sum(matched.values())
        fp = sum(pred_keys.values()) - tp
        fn = sum(gold_keys.values()) - tp

        total_tp += tp
        total_fp += fp
        total_fn += fn

        is_exact = predicted == expected.strip()
        if is_exact:
            exact_matches += 1

        for edit in pred_edits:
            tag_counter[edit.tag] += 1

        per_sentence.append(
            {
                "id": idx,
                "category": item["category"],
                "source": source,
                "expected": expected,
                "predicted": predicted,
                "exact_match": is_exact,
                "latency_sec": round(elapsed, 4),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "predicted_edits": [
                    {"original": e.original, "corrected": e.corrected, "tag": e.tag}
                    for e in pred_edits
                ],
                "gold_edits": [
                    {"original": e.o_str, "corrected": e.c_str, "tag": e.type}
                    for e in gold_edits
                ],
            }
        )

    n = len(EVAL_DATASET)
    total_detected_edits = sum(tag_counter.values())
    tag_distribution = [
        {
            "tag": tag,
            "count": count,
            "percentage": round((count / total_detected_edits) * 100, 2)
            if total_detected_edits
            else 0.0,
        }
        for tag, count in tag_counter.most_common()
    ]

    exact_match_accuracy = exact_matches / n if n else 0.0
    edit_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    edit_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    edit_f1 = (
        (2 * edit_precision * edit_recall / (edit_precision + edit_recall))
        if (edit_precision + edit_recall)
        else 0.0
    )
    beta_sq = 0.5**2
    edit_f0_5 = (
        ((1 + beta_sq) * edit_precision * edit_recall / (beta_sq * edit_precision + edit_recall))
        if (edit_precision + edit_recall)
        else 0.0
    )
    edit_level_accuracy = (
        total_tp / (total_tp + total_fp + total_fn)
        if (total_tp + total_fp + total_fn)
        else 1.0
    )

    summary: dict[str, Any] = {
        "num_sentences": n,
        "model_load_time_sec": round(model_load_sec, 4),
        "total_inference_time_sec": round(total_inference_sec, 4),
        "avg_time_per_sentence_sec": round(total_inference_sec / n, 4) if n else 0.0,
        "exact_match_count": exact_matches,
        "exact_match_accuracy": round(exact_match_accuracy, 4),
        "edit_level_metrics": {
            "true_positives": total_tp,
            "false_positives": total_fp,
            "false_negatives": total_fn,
            "edit_level_accuracy": round(edit_level_accuracy, 4),
            "precision": round(edit_precision, 4),
            "recall": round(edit_recall, 4),
            "f1": round(edit_f1, 4),
            "f0_5": round(edit_f0_5, 4),
        },
        "total_detected_edits": total_detected_edits,
        "tag_distribution": tag_distribution,
        "results": per_sentence,
    }

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_error_chart(tag_distribution, CHART_PATH)
    return summary


def print_summary(summary: dict[str, Any]) -> None:
    """Print evaluation metrics, ERRANT tag breakdown, and mismatches to stdout."""
    em = summary["edit_level_metrics"]
    print("=" * 66)
    print("Explainable Grammar Coach — Evaluation Summary")
    print("=" * 66)
    print(f"Sentences evaluated      : {summary['num_sentences']}")
    print(f"Model load time          : {summary['model_load_time_sec']:.2f} s")
    print(f"Total inference time     : {summary['total_inference_time_sec']:.2f} s")
    print(f"Avg time per sentence    : {summary['avg_time_per_sentence_sec']:.4f} s")
    print(
        f"Exact-match accuracy     : {summary['exact_match_count']}/{summary['num_sentences']} "
        f"({summary['exact_match_accuracy'] * 100:.2f}%)"
    )
    print(
        f"Edit-level accuracy      : {em['edit_level_accuracy'] * 100:.2f}% "
        f"(TP={em['true_positives']}, FP={em['false_positives']}, FN={em['false_negatives']})"
    )
    print(
        f"Edit Precision / Recall  : {em['precision'] * 100:.2f}% / {em['recall'] * 100:.2f}% "
        f"(F1={em['f1'] * 100:.2f}%, F0.5={em['f0_5'] * 100:.2f}%)"
    )
    print("-" * 66)
    print(f"ERRANT Tag Distribution (Total detected edits: {summary['total_detected_edits']})")
    print(f"{'Tag':<18} {'Count':>8} {'Share':>10}")
    for row in summary["tag_distribution"]:
        print(f"{row['tag']:<18} {row['count']:>8} {row['percentage']:>9.2f}%")

    mismatches = [r for r in summary["results"] if not r["exact_match"]]
    print("-" * 66)
    print(f"Non-exact matches ({len(mismatches)}):")
    for r in mismatches:
        print(f"  [{r['id']} | {r['category']}]")
        print(f"    Source   : {r['source']}")
        print(f"    Expected : {r['expected']}")
        print(f"    Predicted: {r['predicted']}")

    print("=" * 66)
    print(f"Saved summary JSON : {SUMMARY_PATH}")
    print(f"Saved chart PNG    : {CHART_PATH}")


if __name__ == "__main__":
    eval_summary = run_evaluation()
    print_summary(eval_summary)
