# Explainable Grammar & Writing Coach

A hybrid NLP web application that not only fixes grammatical errors—it explains **what changed and why** in plain English. Built with Streamlit, Hugging Face `transformers`, PyTorch, spaCy, and ERRANT.

## How It Works

1. **Neural Correction (`pipeline.py`):** Uses `vennify/t5-base-grammar-correction` (`num_beams=5`) to generate grammatical corrections.
2. **Rule-Based Tense Post-Processor (`pipeline.py`):** Runs a lightweight spaCy pass (`enforce_past_tense_for_past_cues`) after T5 to resolve past-time cue clashes (e.g., *"Yesterday I will go college"* → *"Yesterday I went to college."*).
3. **ERRANT Alignment & Tagging:** Compares the original and corrected text to extract structured grammatical error tags (such as `R:VERB:TENSE`, `R:VERB:SVA`, `R:SPELL`, `R:NOUN`, and `R:ORTH`).
4. **Explainable Feedback (`explainer.py`):** Maps each tag (plus special checks like trailing punctuation) to a clear **Why it changed**, **Grammar rule**, and **Writing tip** card.
5. **Interactive UI (`app.py`):** Displays the corrected text, a color-coded diff, and expandable explanation cards.

## Project Structure

- `app.py` — Streamlit web interface
- `pipeline.py` — Hybrid correction pipeline (T5-base + spaCy tense rules + ERRANT)
- `explainer.py` — Deterministic rule-based explanation generator
- `eval.py` — 40-sentence benchmark evaluation and chart generator
- `eval_summary.json` — Saved evaluation metrics and per-sentence predictions
- `error_distribution.png` — Horizontal bar chart of detected ERRANT error tags
- `requirements.txt` — Python dependencies

## Setup & Run Locally

### Windows (PowerShell)

```powershell
git clone [https://github.com/gaLLeon16/explainable-grammar-coach.git](https://github.com/gaLLeon16/explainable-grammar-coach.git)
cd explainable-grammar-coach
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
streamlit run app.py
```

*(On macOS/Linux, replace `.\.venv\Scripts\activate` with `source .venv/bin/activate`.)*

On the first run, PyTorch and the `vennify/t5-base-grammar-correction` model will download automatically into your local cache; subsequent runs work offline. The app opens at `http://localhost:8501`.

### Run Evaluation

```powershell
python eval.py
```

## Benchmark Results (40-Sentence Suite)

Evaluated on a built-in synthetic benchmark of 40 sentences covering tense, subject–verb agreement, determiners, prepositions, spelling, and punctuation:

| Metric | Value |
| --- | --- |
| Sentences evaluated | 40 |
| Model load time | 5.42 s |
| Total inference time | 42.05 s |
| Avg. inference time / sentence | 1.0512 s |
| Exact-match accuracy | 77.50% (31/40) |
| Edit-level accuracy | 76.60% (TP=36, FP=3, FN=8) |
| Precision | 92.31% |
| Recall | 81.82% |
| F1 Score | 86.75% |
| F0.5 Score | 90.00% |

*Top detected ERRANT tags (39 total edits): `R:VERB:TENSE` (7, 17.95%), `R:VERB:SVA` (5, 12.82%), `R:SPELL` (5, 12.82%), `R:OTHER` (4, 10.26%), `R:NOUN` (4, 10.26%).*

*Note: These metrics reflect a 40-sentence built-in benchmark rather than an external corpus like JFLEG or CoNLL-2014.*

![ERRANT Error Distribution](error_distribution.png)