"""Grammar correction and ERRANT edit-extraction pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import errant
import spacy
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_NAME = "vennify/t5-base-grammar-correction"
SPACY_MODEL = "en_core_web_sm"
T5_PREFIX = "grammar: "

_PAST_CUE_WORDS = {"yesterday", "ago"}
_LAST_TIME_NOUNS = {
    "night",
    "week",
    "month",
    "year",
    "weekend",
    "morning",
    "afternoon",
    "evening",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "spring",
    "summer",
    "autumn",
    "fall",
    "winter",
}
_NON_PAST_CUE_WORDS = {"today", "now", "tomorrow", "tonight", "currently", "presently"}

_IRREGULAR_PAST: dict[str, str] = {
    "arise": "arose",
    "awake": "awoke",
    "become": "became",
    "begin": "began",
    "bend": "bent",
    "bet": "bet",
    "bite": "bit",
    "bleed": "bled",
    "blow": "blew",
    "break": "broke",
    "bring": "brought",
    "build": "built",
    "buy": "bought",
    "catch": "caught",
    "choose": "chose",
    "come": "came",
    "cost": "cost",
    "cut": "cut",
    "deal": "dealt",
    "dig": "dug",
    "do": "did",
    "draw": "drew",
    "drink": "drank",
    "drive": "drove",
    "eat": "ate",
    "fall": "fell",
    "feed": "fed",
    "feel": "felt",
    "fight": "fought",
    "find": "found",
    "fly": "flew",
    "forget": "forgot",
    "forgive": "forgave",
    "freeze": "froze",
    "get": "got",
    "give": "gave",
    "go": "went",
    "grow": "grew",
    "hang": "hung",
    "have": "had",
    "hear": "heard",
    "hide": "hid",
    "hit": "hit",
    "hold": "held",
    "hurt": "hurt",
    "keep": "kept",
    "know": "knew",
    "lay": "laid",
    "lead": "led",
    "leave": "left",
    "lend": "lent",
    "let": "let",
    "lie": "lay",
    "lose": "lost",
    "make": "made",
    "mean": "meant",
    "meet": "met",
    "pay": "paid",
    "put": "put",
    "quit": "quit",
    "read": "read",
    "ride": "rode",
    "ring": "rang",
    "rise": "rose",
    "run": "ran",
    "say": "said",
    "see": "saw",
    "seek": "sought",
    "sell": "sold",
    "send": "sent",
    "set": "set",
    "shake": "shook",
    "shine": "shone",
    "shoot": "shot",
    "show": "showed",
    "shut": "shut",
    "sing": "sang",
    "sink": "sank",
    "sit": "sat",
    "sleep": "slept",
    "speak": "spoke",
    "spend": "spent",
    "stand": "stood",
    "steal": "stole",
    "stick": "stuck",
    "swim": "swam",
    "take": "took",
    "teach": "taught",
    "tear": "tore",
    "tell": "told",
    "think": "thought",
    "throw": "threw",
    "understand": "understood",
    "wake": "woke",
    "wear": "wore",
    "win": "won",
    "write": "wrote",
}


@dataclass(frozen=True)
class EditRecord:
    """Represents a single ERRANT-aligned edit between original and corrected text."""

    sentence_index: int
    original: str
    corrected: str
    tag: str
    operation: str
    o_start: int
    o_end: int
    c_start: int
    c_end: int


@dataclass(frozen=True)
class DiffSegment:
    """Represents an inline token/span segment for rendering a color-coded diff."""

    kind: str  # "equal", "insert", "delete", "replace"
    original: str
    corrected: str
    tag: str
    ws_after: str


@dataclass(frozen=True)
class PipelineResources:
    """Loaded Hugging Face, spaCy, and ERRANT resources."""

    tokenizer: Any
    model: Any
    device: str
    nlp: Any
    annotator: Any


def load_resources() -> PipelineResources:
    """Load the T5 grammar model, spaCy pipeline, and ERRANT annotator."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, local_files_only=True)
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    nlp = spacy.load(SPACY_MODEL)
    annotator = errant.load("en", nlp=nlp)

    return PipelineResources(
        tokenizer=tokenizer,
        model=model,
        device=device,
        nlp=nlp,
        annotator=annotator,
    )


def correct_sentence(sentence: str, resources: PipelineResources) -> str:
    """Correct a single sentence with vennify/t5-base-grammar-correction."""
    cleaned = sentence.strip()
    if not cleaned:
        return ""

    prompt = f"{T5_PREFIX}{cleaned}"
    inputs = resources.tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    ).to(resources.device)

    with torch.no_grad():
        outputs = resources.model.generate(
            **inputs,
            max_new_tokens=256,
            num_beams=5,
            early_stopping=True,
        )

    corrected = resources.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    return corrected or cleaned


def _count_vowel_groups(word: str) -> int:
    """Count contiguous vowel groups as a rough syllable estimate for -ed doubling."""
    vowels = set("aeiou")
    count = 0
    in_vowel = False
    for ch in word.lower():
        if ch in vowels:
            if not in_vowel:
                count += 1
                in_vowel = True
        else:
            in_vowel = False
    return count


def _to_simple_past(lemma: str, surface: str = "", subj_tokens: list[Any] | None = None) -> str:
    """Convert a verb lemma/surface to simple past using irregular lookup + -ed fallback."""
    base = lemma.lower()
    lower_surface = surface.lower()

    if base == "be" or lower_surface in {"is", "am", "are"}:
        if lower_surface == "are":
            past = "were"
        elif lower_surface in {"is", "am"}:
            past = "was"
        elif subj_tokens and any(
            s.lower_ in {"you", "we", "they"} or s.tag_ in {"NNS", "NNPS"}
            for s in subj_tokens
        ):
            past = "were"
        else:
            past = "was"
    elif base in _IRREGULAR_PAST:
        past = _IRREGULAR_PAST[base]
    elif base.endswith("e"):
        past = f"{base}d"
    elif len(base) >= 2 and base.endswith("y") and base[-2] not in "aeiou":
        past = f"{base[:-1]}ied"
    elif (
        len(base) >= 3
        and base[-1] not in "aeiouwxy"
        and base[-2] in "aeiou"
        and base[-3] not in "aeiou"
        and _count_vowel_groups(base) == 1
    ):
        past = f"{base}{base[-1]}ed"
    else:
        past = f"{base}ed"

    if surface and surface[:1].isupper():
        return past[0].upper() + past[1:]
    return past


def _clause_head(token: Any) -> Any:
    """Walk up the dependency tree from a time cue to its governing clause verb/aux."""
    curr = token
    clause_deps = {"ROOT", "ccomp", "advcl", "relcl", "conj", "parataxis"}
    while curr.head != curr:
        curr = curr.head
        if curr.pos_ in {"VERB", "AUX"} and curr.dep_ in clause_deps:
            return curr
    return curr


def _has_non_past_cue(head_token: Any) -> bool:
    """Return True if the clause directly carries an explicit present or future marker."""
    for child in head_token.children:
        if child.lower_ in _NON_PAST_CUE_WORDS:
            return True
        if child.lower_ in {"week", "month", "year", "day"} and any(
            gc.lower_ == "next" for gc in child.children
        ):
            return True
    return False


def _find_past_cued_heads(doc: Any) -> set[int]:
    """Identify finite clause heads governed by an explicit past-time cue."""
    cued_heads: set[int] = set()

    for i, tok in enumerate(doc):
        lower = tok.lower_
        is_past_cue = False

        if lower in _PAST_CUE_WORDS:
            is_past_cue = True
        elif lower in _LAST_TIME_NOUNS:
            has_last_child = any(c.lower_ == "last" for c in tok.children)
            has_prev_last = i > 0 and doc[i - 1].lower_ == "last"
            is_past_cue = has_last_child or has_prev_last

        if is_past_cue:
            head = _clause_head(tok)
            if head.pos_ in {"VERB", "AUX"} and not _has_non_past_cue(head):
                cued_heads.add(head.i)

    # Propagate to coordinated verbs (e.g. "Yesterday I wake up and eat")
    for head_idx in list(cued_heads):
        head = doc[head_idx]
        for child in head.children:
            if (
                child.dep_ == "conj"
                and child.pos_ in {"VERB", "AUX"}
                and not _has_non_past_cue(child)
            ):
                cued_heads.add(child.i)

    return cued_heads


def enforce_past_tense_for_past_cues(sentence: str, nlp: Any) -> str:
    """Post-process a sentence to fix future modals or present verbs with past-time cues."""
    if not sentence.strip():
        return sentence

    doc = nlp(sentence)
    cued_heads = _find_past_cued_heads(doc)
    if not cued_heads:
        return sentence

    replacements: dict[int, str] = {}

    for head_idx in sorted(cued_heads):
        head = doc[head_idx]
        if head.pos_ not in {"VERB", "AUX"}:
            continue

        subj_tokens = [c for c in head.children if c.dep_ in {"nsubj", "nsubjpass"}]
        aux_children = [c for c in head.children if c.dep_ in {"aux", "auxpass"}]
        has_neg = any(c.dep_ == "neg" or c.lower_ in {"not", "n't"} for c in head.children)

        future_modal = next(
            (a for a in aux_children if a.lower_ in {"will", "shall", "'ll", "wo"}),
            None,
        )
        if future_modal is not None:
            if has_neg:
                rep = "Did" if future_modal.text[:1].isupper() else "did"
                replacements[future_modal.i] = rep
            else:
                replacements[future_modal.i] = ""
                surface_for_case = future_modal.text if future_modal.text[:1].isupper() else head.text
                replacements[head.i] = _to_simple_past(
                    head.lemma_, surface_for_case, subj_tokens
                )
            continue

        present_do = next(
            (a for a in aux_children if a.lower_ in {"do", "does"}),
            None,
        )
        if present_do is not None:
            replacements[present_do.i] = "Did" if present_do.text[:1].isupper() else "did"
            continue

        present_be = next(
            (a for a in aux_children if a.lower_ in {"is", "am", "are"}),
            None,
        )
        if present_be is not None:
            past_be = "were" if present_be.lower_ == "are" else "was"
            if present_be.text[:1].isupper():
                past_be = past_be.capitalize()
            replacements[present_be.i] = past_be
            continue

        if aux_children:
            continue

        if head.tag_ in {"VBP", "VBZ"}:
            replacements[head.i] = _to_simple_past(head.lemma_, head.text, subj_tokens)

    if not replacements:
        return sentence

    parts: list[str] = []
    for tok in doc:
        if tok.i in replacements:
            rep = replacements[tok.i]
            if rep == "":
                continue
            parts.append(rep + tok.whitespace_)
        else:
            parts.append(tok.text + tok.whitespace_)

    return "".join(parts).strip()


def _build_sentence_diff_segments(
    orig_doc: Any,
    cor_doc: Any,
    edits: list[Any],
) -> list[DiffSegment]:
    """Build ordered inline diff segments from ERRANT edits on a sentence pair."""
    segments: list[DiffSegment] = []
    sorted_edits = sorted(edits, key=lambda e: (e.o_start, e.o_end, e.c_start, e.c_end))

    edits_by_pos: dict[int, list[Any]] = {}
    for edit in sorted_edits:
        edits_by_pos.setdefault(edit.o_start, []).append(edit)

    idx = 0
    num_tokens = len(orig_doc)

    while idx <= num_tokens:
        for edit in edits_by_pos.get(idx, []):
            if edit.o_start == edit.o_end:
                ws_after = cor_doc[edit.c_end - 1].whitespace_ if edit.c_end > edit.c_start else " "
                if segments and not segments[-1].ws_after and edit.c_start > 0:
                    prev_cor_ws = cor_doc[edit.c_start - 1].whitespace_
                    if prev_cor_ws:
                        last = segments.pop()
                        segments.append(
                            DiffSegment(
                                kind=last.kind,
                                original=last.original,
                                corrected=last.corrected,
                                tag=last.tag,
                                ws_after=prev_cor_ws,
                            )
                        )
                segments.append(
                    DiffSegment(
                        kind="insert",
                        original="",
                        corrected=edit.c_str,
                        tag=edit.type,
                        ws_after=ws_after,
                    )
                )

        if idx == num_tokens:
            break

        span_edit = next(
            (e for e in edits_by_pos.get(idx, []) if e.o_end > e.o_start),
            None,
        )
        if span_edit is not None:
            ws_after = orig_doc[span_edit.o_end - 1].whitespace_
            kind = "delete" if not span_edit.c_str else "replace"
            segments.append(
                DiffSegment(
                    kind=kind,
                    original=span_edit.o_str,
                    corrected=span_edit.c_str,
                    tag=span_edit.type,
                    ws_after=ws_after,
                )
            )
            idx = span_edit.o_end
            continue

        token = orig_doc[idx]
        segments.append(
            DiffSegment(
                kind="equal",
                original=token.text,
                corrected=token.text,
                tag="",
                ws_after=token.whitespace_,
            )
        )
        idx += 1

    return segments


def analyze_text(text: str, resources: PipelineResources) -> dict[str, Any]:
    """Correct input text sentence-by-sentence and extract ERRANT-tagged edits.

    Returns a dictionary containing:
      - original_text: str
      - corrected_text: str
      - edits: list[EditRecord]
      - diff_lines: list[list[DiffSegment]] (one list per non-empty paragraph line)
    """
    normalized = text.strip()
    if not normalized:
        return {
            "original_text": "",
            "corrected_text": "",
            "edits": [],
            "diff_lines": [],
        }

    paragraphs = text.splitlines()
    corrected_paragraphs: list[str] = []
    all_edits: list[EditRecord] = []
    diff_lines: list[list[DiffSegment]] = []
    sentence_idx = 0

    for para in paragraphs:
        stripped_para = para.strip()
        if not stripped_para:
            corrected_paragraphs.append("")
            diff_lines.append([])
            continue

        doc = resources.nlp(stripped_para)
        para_corrected_sents: list[str] = []
        para_segments: list[DiffSegment] = []

        for sent in doc.sents:
            orig_sent = sent.text.strip()
            if not orig_sent:
                continue

            cor_sent = correct_sentence(orig_sent, resources)
            cor_sent = enforce_past_tense_for_past_cues(cor_sent, resources.nlp)
            para_corrected_sents.append(cor_sent)

            orig_parsed = resources.annotator.parse(orig_sent)
            cor_parsed = resources.annotator.parse(cor_sent)
            raw_edits = resources.annotator.annotate(orig_parsed, cor_parsed)
            edits = [e for e in raw_edits if e.type != "noop"]

            for e in edits:
                op = e.type.split(":", 1)[0] if e.type else "R"
                all_edits.append(
                    EditRecord(
                        sentence_index=sentence_idx,
                        original=e.o_str,
                        corrected=e.c_str,
                        tag=e.type,
                        operation=op,
                        o_start=e.o_start,
                        o_end=e.o_end,
                        c_start=e.c_start,
                        c_end=e.c_end,
                    )
                )

            sent_segments = _build_sentence_diff_segments(orig_parsed, cor_parsed, edits)
            if para_segments and para_segments[-1].ws_after == "":
                last = para_segments.pop()
                para_segments.append(
                    DiffSegment(
                        kind=last.kind,
                        original=last.original,
                        corrected=last.corrected,
                        tag=last.tag,
                        ws_after=" ",
                    )
                )
            para_segments.extend(sent_segments)
            sentence_idx += 1

        corrected_paragraphs.append(" ".join(para_corrected_sents))
        diff_lines.append(para_segments)

    return {
        "original_text": text,
        "corrected_text": "\n".join(corrected_paragraphs).strip(),
        "edits": all_edits,
        "diff_lines": diff_lines,
    }
