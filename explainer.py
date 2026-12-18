"""Plain-English explanations, grammar rules, and writing tips for ERRANT tags."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TagExplanation:
    """Structured explanation for a single ERRANT edit type."""

    title: str
    explanation: str
    rule: str
    tip: str


ERRANT_EXPLANATIONS: dict[str, TagExplanation] = {
    "R:VERB:SVA": TagExplanation(
        title="Subject–Verb Agreement",
        explanation="The verb form was changed so it agrees in number and person with its subject.",
        rule="Singular subjects take singular verbs (e.g., 'she walks'), while plural subjects and 'I'/'you' take plural/base verbs (e.g., 'they walk').",
        tip="Find the main subject before the verb—ignore prepositional phrases in between—and check whether it is singular or plural.",
    ),
    "R:VERB:TENSE": TagExplanation(
        title="Verb Tense",
        explanation="The verb tense was adjusted to match the timeline of the sentence or surrounding context.",
        rule="Keep verb tenses consistent with time markers (like 'yesterday' or 'next week') and neighboring clauses unless the timeframe intentionally shifts.",
        tip="Look for time clues in the sentence and verify that every verb matches when the action happens.",
    ),
    "R:VERB:FORM": TagExplanation(
        title="Verb Form",
        explanation="The verb was changed to the grammatical form required here (such as an infinitive, gerund, or participle).",
        rule="Certain verbs, prepositions, and auxiliary constructions require a specific verb form (e.g., 'enjoy reading', 'want to go', 'have eaten').",
        tip="Check the word right before the verb—modals take a bare infinitive, 'have' takes a past participle, and prepositions take '-ing' forms.",
    ),
    "R:VERB:INFL": TagExplanation(
        title="Verb Inflection",
        explanation="A non-standard or irregular verb ending was corrected to the standard conjugated form.",
        rule="Irregular verbs (like 'go/went/gone' or 'write/wrote/written') follow specific patterns instead of regular '-ed' endings.",
        tip="Watch out for irregular past-tense and past-participle forms rather than adding '-ed' automatically.",
    ),
    "R:VERB": TagExplanation(
        title="Verb Choice",
        explanation="A different verb was chosen to make the sentence grammatical or more natural.",
        rule="Some contexts pair with specific verbs or auxiliaries (such as 'make a decision' rather than 'do a decision').",
        tip="Read the verb together with its object to check whether the phrasing sounds natural and idiomatic.",
    ),
    "M:VERB": TagExplanation(
        title="Missing Verb",
        explanation="A required verb (often a linking or auxiliary verb like 'is', 'are', or 'have') was inserted.",
        rule="Every complete English clause needs a finite verb (or auxiliary + main verb) to express an action or state.",
        tip="Check that each subject in your sentence has an explicit verb—don't drop 'be' verbs before adjectives or '-ing' verbs.",
    ),
    "M:VERB:FORM": TagExplanation(
        title="Missing Verb Form / Infinitive Marker",
        explanation="A missing word needed to complete the verb construction (such as 'to' before an infinitive or a helping verb like 'be'/'have') was inserted.",
        rule="Many verb constructions require an infinitive marker ('want to go', 'need to finish') or an auxiliary verb ('is going', 'has been') to be grammatically complete.",
        tip="Check whether the verb phrase needs 'to' before a second verb or an auxiliary like 'is', 'are', or 'have' before a participle.",
    ),
    "M:DET": TagExplanation(
        title="Missing Determiner / Article",
        explanation="An article ('a', 'an', 'the') or other determiner was added before a noun.",
        rule="Singular countable nouns in English almost always require a determiner ('a book', 'the idea', 'my laptop').",
        tip="Whenever you write a singular countable noun, check whether it needs 'a/an' (general), 'the' (specific), or a possessive.",
    ),
    "U:DET": TagExplanation(
        title="Unnecessary Determiner / Article",
        explanation="An extra article or determiner was removed because the noun phrase doesn't need one.",
        rule="Plural or uncountable nouns used in a general sense (e.g., 'information', 'dogs') and most proper nouns usually omit 'the' or 'a'.",
        tip="Ask yourself if you mean a specific item or the concept in general; general uncountable or plural nouns usually drop 'the'.",
    ),
    "R:DET": TagExplanation(
        title="Determiner / Article Choice",
        explanation="One determiner or article (such as 'a' vs. 'an' vs. 'the', or 'this' vs. 'these') was swapped for a better fit.",
        rule="Use 'a' before consonant sounds, 'an' before vowel sounds, 'the' for specific/known nouns, and match 'this/that' (singular) vs. 'these/those' (plural).",
        tip="Check both the sound of the following word ('an hour', 'a university') and whether the noun is singular or plural.",
    ),
    "R:PREP": TagExplanation(
        title="Preposition Choice",
        explanation="The preposition was replaced with one that fits the intended relationship or expression.",
        rule="Prepositions express specific relationships of time, place, and direction, and many verbs/adjectives require fixed prepositions (e.g., 'interested in', 'arrive at').",
        tip="Double-check common verb/adjective + preposition pairs when a sentence feels slightly off.",
    ),
    "M:PREP": TagExplanation(
        title="Missing Preposition",
        explanation="A needed preposition (such as 'to', 'in', 'for', or 'of') was inserted to connect the words properly.",
        rule="Intransitive verbs and certain expressions require a preposition before taking an object (e.g., 'listen to music', 'wait for someone').",
        tip="Verify whether the verb can take an object directly or needs a linking preposition like 'to', 'for', or 'about'.",
    ),
    "U:PREP": TagExplanation(
        title="Unnecessary Preposition",
        explanation="An extra preposition was removed because the verb or phrase connects directly to its object.",
        rule="Transitive verbs (like 'discuss', 'enter', 'reach', 'answer') take direct objects without a preposition (e.g., 'discuss the plan', not 'discuss about the plan').",
        tip="Remember that verbs like 'discuss', 'emphasize', and 'approach' don't take 'about' or 'to' before their direct object.",
    ),
    "R:NOUN:NUM": TagExplanation(
        title="Singular / Plural Noun",
        explanation="The noun was switched between singular and plural to match the meaning or quantifier.",
        rule="Countable nouns take plural forms after numbers > 1 or plural quantifiers ('many', 'several', 'few'), while uncountable nouns stay singular.",
        tip="Look at nearby numbers, determiners ('each', 'many', 'several'), and verbs to confirm whether the noun should be singular or plural.",
    ),
    "R:NOUN": TagExplanation(
        title="Noun Choice",
        explanation="A noun was replaced with a more accurate or grammatically fitting noun.",
        rule="Choose the noun form that fits the meaning and part of speech required by the sentence.",
        tip="Make sure you aren't using a verb or adjective form where a noun is needed (e.g., 'success' instead of 'succeed').",
    ),
    "R:PRON": TagExplanation(
        title="Pronoun Choice",
        explanation="The pronoun was updated so it matches its role, number, or antecedent.",
        rule="Pronouns must agree with the noun they refer to in number and person, and match subject ('I/he/they') vs. object ('me/him/them') position.",
        tip="Test compound pronouns by removing the other person (e.g., 'She gave it to [him and] me').",
    ),
    "R:ADJ": TagExplanation(
        title="Adjective Choice",
        explanation="The adjective was updated for accurate form, comparison, or word choice.",
        rule="Adjectives modify nouns and follow comparative/superlative rules ('better/best', 'more/most') without double comparisons like 'more better'.",
        tip="Confirm you're using an adjective (not an adverb) to describe nouns, and avoid combining '-er' with 'more'.",
    ),
    "R:ADV": TagExplanation(
        title="Adverb Choice",
        explanation="The adverb was adjusted to properly modify a verb, adjective, or clause.",
        rule="Adverbs (often ending in '-ly', plus words like 'well' and 'fast') modify verbs, adjectives, and other adverbs—not nouns.",
        tip="Ask 'how?', 'when?', or 'to what degree?'—if you're modifying an action rather than a noun, you usually need an adverb (e.g., 'did well', not 'did good').",
    ),
    "R:PART": TagExplanation(
        title="Particle / Infinitive Marker Choice",
        explanation="The particle (such as the infinitive marker 'to' or a phrasal-verb particle like 'up'/'out') was replaced.",
        rule="Purpose and infinitive clauses use 'to + base verb' (e.g., 'went to buy'), while phrasal verbs pair with specific particles (e.g., 'find out', 'give up').",
        tip="Use 'to + verb' rather than 'for + verb' to express purpose, and check phrasal verbs as a complete unit.",
    ),
    "R:SPELL": TagExplanation(
        title="Spelling",
        explanation="A misspelled word was corrected to its standard spelling.",
        rule="Standard English spelling ensures clarity and avoids confusion with look-alike words.",
        tip="Double-check commonly confused spellings (like 'definitely', 'separate', or 'receive') and homophones ('their/there/they're').",
    ),
    "R:ORTH": TagExplanation(
        title="Capitalization & Spacing",
        explanation="Capitalization or word spacing (such as splitting/joining words) was corrected.",
        rule="Capitalize the first word of a sentence, 'I', and proper nouns; keep closed/open compound words consistent.",
        tip="Scan sentence openings, proper names, and compound words like 'a lot' (two words) or 'everyday' vs. 'every day'.",
    ),
    "M:PUNCT": TagExplanation(
        title="Missing Punctuation",
        explanation="A punctuation mark (such as a comma, period, or apostrophe) was added for clarity and structure.",
        rule="Use punctuation to separate independent clauses, follow introductory phrases, mark possession/contractions, and close sentences.",
        tip="Pause where your voice naturally breaks—if you see an introductory phrase or two joined clauses, a comma may be needed.",
    ),
    "U:PUNCT": TagExplanation(
        title="Unnecessary Punctuation",
        explanation="An extra or misplaced punctuation mark was removed.",
        rule="Avoid placing single commas directly between a subject and its verb, or adding unneeded apostrophes to plural nouns.",
        tip="Check apostrophes carefully: 'it's' means 'it is', while 'its' shows possession; regular plurals don't need apostrophes.",
    ),
    "R:PUNCT": TagExplanation(
        title="Punctuation Choice",
        explanation="One punctuation mark was replaced with a more appropriate one (e.g., comma vs. semicolon or period).",
        rule="Independent clauses cannot be joined by a comma alone (comma splice)—use a period, semicolon, or comma + coordinating conjunction.",
        tip="If both sides of a comma can stand alone as full sentences, replace the comma with a period, semicolon, or ', and/but/so'.",
    ),
    "R:WO": TagExplanation(
        title="Word Order",
        explanation="Words were reordered to follow natural English syntax.",
        rule="Standard English follows Subject–Verb–Object order, places most adjectives before nouns, and keeps embedded questions in statement order.",
        tip="In indirect questions like 'I wonder where he is', keep the subject before the verb ('where he is', not 'where is he').",
    ),
    "R:MORPH": TagExplanation(
        title="Word Form (Morphology)",
        explanation="The word was changed to a different grammatical form of the same root (e.g., noun vs. adjective vs. adverb).",
        rule="Words must match the part of speech required by their slot in the sentence (e.g., 'decide' vs. 'decision' vs. 'decisive').",
        tip="Check whether the sentence needs a person/thing (noun), action (verb), description (adjective), or manner (adverb).",
    ),
    "R:OTHER": TagExplanation(
        title="Phrasing & Grammar Adjustment",
        explanation="This span was rephrased to fix wording, idiomatic usage, or multiple overlapping grammar issues together.",
        rule="When several small words or structures interact (such as tense, prepositions, or fixed expressions), English often requires adjusting the phrase as a unit.",
        tip="Compare the original and corrected phrases side by side to notice how missing connectors, tense markers, or word choices work together.",
    ),
}

_OP_LABELS: dict[str, tuple[str, str]] = {
    "M": ("Missing", "A missing element was inserted."),
    "R": ("Replacement", "An element was replaced with a more accurate form."),
    "U": ("Unnecessary", "An unnecessary element was removed."),
}

_CAT_LABELS: dict[str, str] = {
    "ADJ": "Adjective",
    "ADV": "Adverb",
    "CONJ": "Conjunction",
    "CONTR": "Contraction",
    "DET": "Determiner / Article",
    "MORPH": "Word Form",
    "NOUN": "Noun",
    "ORTH": "Capitalization / Spacing",
    "OTHER": "Phrasing / Grammar",
    "PART": "Particle",
    "PREP": "Preposition",
    "PRON": "Pronoun",
    "PUNCT": "Punctuation",
    "SPELL": "Spelling",
    "VERB": "Verb",
    "WO": "Word Order",
    "FORM": "Form",
    "INFL": "Inflection",
    "NUM": "Number (Singular/Plural)",
    "POSS": "Possessive",
    "SVA": "Subject–Verb Agreement",
    "TENSE": "Tense",
}


_TRAILING_PUNCT = ".!?,;:"


def _explain_trailing_punctuation(
    tag: str,
    original: str,
    corrected: str,
) -> dict[str, str | bool] | None:
    """Return a clear punctuation explanation when an edit only adds or replaces trailing punctuation."""
    if not original or not corrected or original == corrected:
        return None

    orig_base = original.rstrip(_TRAILING_PUNCT)
    cor_base = corrected.rstrip(_TRAILING_PUNCT)
    if not orig_base or orig_base != cor_base:
        return None

    orig_punct = original[len(orig_base):]
    cor_punct = corrected[len(cor_base):]

    if not orig_punct and cor_punct:
        return {
            "tag": tag,
            "title": "Missing Punctuation",
            "explanation": (
                f'Added trailing punctuation ("{cor_punct}") after "{orig_base}" to close or separate the thought clearly.'
            ),
            "rule": (
                "Complete sentences end with terminal punctuation ('.', '?', or '!'), and clauses or list items use commas, semicolons, or colons to mark boundaries."
            ),
            "tip": "Check the end of every sentence and clause to make sure you didn't leave out a closing period, question mark, or comma.",
            "change_summary": _format_change_summary(tag, original, corrected),
            "is_fallback": False,
        }

    if orig_punct and cor_punct and orig_punct != cor_punct:
        return {
            "tag": tag,
            "title": "Punctuation Choice",
            "explanation": (
                f'Replaced trailing punctuation ("{orig_punct}" → "{cor_punct}") after "{orig_base}" to match the sentence structure.'
            ),
            "rule": (
                "Use a period, question mark, or exclamation point to end a complete sentence, and avoid ending or joining independent clauses with the wrong mark."
            ),
            "tip": "Check whether the sentence is a statement ('.'), question ('?'), or pause within a sentence (',' or ';').",
            "change_summary": _format_change_summary(tag, original, corrected),
            "is_fallback": False,
        }

    return None


def explain_edit(tag: str, original: str = "", corrected: str = "") -> dict[str, str | bool]:
    """Return a plain-English explanation, grammar rule, and writing tip for an ERRANT tag.

    Falls back cleanly for rare or compound ERRANT tags not listed in ERRANT_EXPLANATIONS.
    """
    trailing_punct_info = _explain_trailing_punctuation(tag, original, corrected)
    if trailing_punct_info is not None:
        return trailing_punct_info

    if tag in ERRANT_EXPLANATIONS:
        entry = ERRANT_EXPLANATIONS[tag]
        return {
            "tag": tag,
            "title": entry.title,
            "explanation": entry.explanation,
            "rule": entry.rule,
            "tip": entry.tip,
            "change_summary": _format_change_summary(tag, original, corrected),
            "is_fallback": False,
        }

    parts = tag.split(":")
    op_code = parts[0] if parts else "R"
    op_word, op_desc = _OP_LABELS.get(op_code, ("Grammar Edit", "The text was adjusted for clarity."))
    cat_names = [_CAT_LABELS.get(part, part.title()) for part in parts[1:] if part]
    category_phrase = " – ".join(cat_names) if cat_names else "General Grammar"

    title = f"{op_word} {category_phrase}"
    explanation = (
        f"{op_desc} Specifically, this edit adjusts the {category_phrase.lower()} in this part of the sentence."
    )
    rule = (
        f"English grammar and usage conventions govern how {category_phrase.lower()} elements fit within a clause."
    )
    tip = "Read the original and corrected sentence side by side to see how this adjustment improves accuracy and flow."

    return {
        "tag": tag,
        "title": title,
        "explanation": explanation,
        "rule": rule,
        "tip": tip,
        "change_summary": _format_change_summary(tag, original, corrected),
        "is_fallback": True,
    }


def _format_change_summary(tag: str, original: str, corrected: str) -> str:
    """Create a concise human-readable summary of the text change."""
    op = tag.split(":", 1)[0] if tag else ""
    if op == "M" or (not original and corrected):
        return f'Inserted "{corrected}"'
    if op == "U" or (original and not corrected):
        return f'Removed "{original}"'
    return f'Changed "{original}" to "{corrected}"'
