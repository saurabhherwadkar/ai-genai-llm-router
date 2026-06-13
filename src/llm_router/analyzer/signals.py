# Signals module — individual complexity signal extraction functions
"""Pure functions that extract individual complexity signals from query text.

Each function takes the query text and analysis configuration, and returns
a ComplexitySignal with a normalized score between 0.0 and 1.0.
These functions have no side effects and are trivially unit-testable.
"""

from __future__ import annotations  # Enable modern type annotations

import re  # Regular expressions for pattern matching
from collections import Counter  # Efficient word frequency counting

from llm_router.config.schema import AnalysisConfig  # Analysis settings
from llm_router.models.data_models import ComplexitySignal  # Return type


def score_length(text: str, config: AnalysisConfig) -> ComplexitySignal:
    """Score query complexity based on word count length.

    Longer queries tend to be more complex as they contain more context,
    constraints, or multi-part requests.

    Args:
        text: The query text to analyze.
        config: Analysis configuration containing length thresholds.

    Returns:
        ComplexitySignal with score from 0.0 (very short) to 1.0 (very long).
    """
    # Count words by splitting on whitespace boundaries
    word_count = len(text.split())
    # Get configured threshold values for length categories
    thresholds = config.length_thresholds

    # Score based on which threshold range the word count falls into
    if word_count <= thresholds.short:
        # Short queries are typically simple factual questions
        score = 0.1
    elif word_count <= thresholds.medium:
        # Medium queries have moderate complexity
        score = 0.3 + 0.3 * (
            (word_count - thresholds.short)
            / (thresholds.medium - thresholds.short)
        )
    elif word_count <= thresholds.long:
        # Long queries often involve multiple sub-questions or context
        score = 0.6 + 0.2 * (
            (word_count - thresholds.medium)
            / (thresholds.long - thresholds.medium)
        )
    else:
        # Very long queries are almost certainly complex multi-part requests
        score = min(1.0, 0.8 + 0.2 * (word_count - thresholds.long) / 500)

    # Build the explanation string describing the scoring rationale
    explanation = f"Word count: {word_count} (thresholds: short={thresholds.short}, medium={thresholds.medium}, long={thresholds.long})"

    # Return the signal with its score clamped to valid range
    return ComplexitySignal(name="length", score=min(1.0, max(0.0, score)), explanation=explanation)


def score_vocabulary(text: str, config: AnalysisConfig) -> ComplexitySignal:
    """Score query complexity based on vocabulary richness.

    Measures type-token ratio (unique words / total words) and average
    word length as proxies for vocabulary sophistication.

    Args:
        text: The query text to analyze.
        config: Analysis configuration (unused but kept for consistent interface).

    Returns:
        ComplexitySignal with score from 0.0 (basic vocab) to 1.0 (rich vocab).
    """
    # Tokenize by extracting alphabetic words and lowercasing
    words = re.findall(r"[a-zA-Z]+", text.lower())

    # Handle edge case of no alphabetic words
    if not words:
        return ComplexitySignal(
            name="vocabulary",
            score=0.0,
            explanation="No alphabetic words found in query",
        )

    # Calculate type-token ratio (unique words / total words)
    unique_words = set(words)
    # TTR approaches 1.0 for diverse vocabulary
    type_token_ratio = len(unique_words) / len(words)

    # Calculate average word length as a sophistication proxy
    avg_word_length = sum(len(w) for w in words) / len(words)

    # Normalize average word length (typical range: 3-10 characters)
    length_score = min(1.0, max(0.0, (avg_word_length - 3.0) / 7.0))

    # Combine TTR and word length with equal weighting
    combined_score = 0.6 * type_token_ratio + 0.4 * length_score

    # Build explanation with computed metrics
    explanation = (
        f"Type-token ratio: {type_token_ratio:.2f}, "
        f"avg word length: {avg_word_length:.1f} chars, "
        f"unique words: {len(unique_words)}/{len(words)}"
    )

    # Return the vocabulary complexity signal
    return ComplexitySignal(
        name="vocabulary",
        score=min(1.0, max(0.0, combined_score)),
        explanation=explanation,
    )


def score_domain_keywords(text: str, config: AnalysisConfig) -> ComplexitySignal:
    """Score query complexity based on presence of domain-specific keywords.

    Detects technical, academic, code-related, and math-related terminology
    that indicates specialized or complex subject matter.

    Args:
        text: The query text to analyze.
        config: Analysis configuration containing keyword lists.

    Returns:
        ComplexitySignal with score from 0.0 (no domain terms) to 1.0 (many).
    """
    # Convert to lowercase for case-insensitive keyword matching
    text_lower = text.lower()
    # Get the configured keyword lists
    keywords = config.domain_keywords

    # Count matches in each domain category
    technical_count = sum(1 for kw in keywords.technical if kw.lower() in text_lower)
    # Count academic terminology matches
    academic_count = sum(1 for kw in keywords.academic if kw.lower() in text_lower)
    # Count code indicator matches
    code_count = sum(1 for kw in keywords.code_indicators if kw.lower() in text_lower)
    # Count math indicator matches
    math_count = sum(1 for kw in keywords.math_indicators if kw.lower() in text_lower)

    # Sum all domain keyword matches
    total_matches = technical_count + academic_count + code_count + math_count

    # Score scales with match count (diminishing returns after 5+ matches)
    if total_matches == 0:
        score = 0.0
    elif total_matches <= 2:
        # Few matches suggest moderate domain specificity
        score = 0.3
    elif total_matches <= 5:
        # Several matches indicate strong domain complexity
        score = 0.5 + 0.1 * (total_matches - 2)
    else:
        # Many matches indicate highly specialized content
        score = min(1.0, 0.8 + 0.04 * (total_matches - 5))

    # Build explanation listing match counts per category
    explanation = (
        f"Domain keyword matches: technical={technical_count}, "
        f"academic={academic_count}, code={code_count}, math={math_count} "
        f"(total={total_matches})"
    )

    # Return the domain keywords complexity signal
    return ComplexitySignal(
        name="domain_keywords",
        score=min(1.0, max(0.0, score)),
        explanation=explanation,
    )


def score_question_type(text: str, config: AnalysisConfig) -> ComplexitySignal:
    """Score query complexity based on the type of question being asked.

    Classifies the query into categories (factual, analytical, creative,
    reasoning) and assigns complexity scores accordingly.

    Args:
        text: The query text to analyze.
        config: Analysis configuration (keywords used for detection).

    Returns:
        ComplexitySignal with score from 0.0 (factual) to 1.0 (deep reasoning).
    """
    # Convert to lowercase for pattern matching
    text_lower = text.lower()

    # Patterns indicating simple factual questions (low complexity)
    factual_patterns = [
        r"^what is\b",
        r"^who is\b",
        r"^when (was|did|is)\b",
        r"^where (is|was|are)\b",
        r"^how (many|much|old|long|far|tall)\b",
        r"^define\b",
        r"^name\b",
    ]

    # Patterns indicating analytical questions (medium complexity)
    analytical_patterns = [
        r"\bwhy\b",
        r"\bhow does\b",
        r"\bexplain\b",
        r"\bdescribe\b",
        r"\bcompare\b",
        r"\bcontrast\b",
        r"\bdifference between\b",
    ]

    # Patterns indicating deep reasoning questions (high complexity)
    reasoning_patterns = [
        r"\bdesign\b",
        r"\bimplement\b",
        r"\barchitect\b",
        r"\boptimize\b",
        r"\bdebug\b",
        r"\brefactor\b",
        r"\bprove\b",
        r"\bderive\b",
        r"\bcritique\b",
        r"\bevaluate the .+ of\b",
    ]

    # Count pattern matches in each category
    factual_hits = sum(1 for p in factual_patterns if re.search(p, text_lower))
    # Count analytical pattern matches
    analytical_hits = sum(1 for p in analytical_patterns if re.search(p, text_lower))
    # Count reasoning pattern matches
    reasoning_hits = sum(1 for p in reasoning_patterns if re.search(p, text_lower))

    # Determine the dominant question type and assign score
    if reasoning_hits >= 2 or (reasoning_hits >= 1 and analytical_hits >= 1):
        # Strong reasoning indicators suggest high complexity
        score = 0.9
        question_type = "reasoning"
    elif reasoning_hits >= 1:
        # Single reasoning indicator suggests above-average complexity
        score = 0.7
        question_type = "reasoning"
    elif analytical_hits >= 2:
        # Multiple analytical indicators suggest moderate-high complexity
        score = 0.6
        question_type = "analytical"
    elif analytical_hits >= 1:
        # Single analytical indicator suggests moderate complexity
        score = 0.4
        question_type = "analytical"
    elif factual_hits >= 1:
        # Factual patterns suggest low complexity
        score = 0.1
        question_type = "factual"
    else:
        # No clear pattern match defaults to moderate complexity
        score = 0.3
        question_type = "general"

    # Build explanation with detected category
    explanation = (
        f"Question type: {question_type} "
        f"(factual={factual_hits}, analytical={analytical_hits}, "
        f"reasoning={reasoning_hits})"
    )

    # Return the question type complexity signal
    return ComplexitySignal(
        name="question_type",
        score=min(1.0, max(0.0, score)),
        explanation=explanation,
    )


def score_code_math_presence(text: str, config: AnalysisConfig) -> ComplexitySignal:
    """Score query complexity based on presence of code or mathematical content.

    Code and math content typically require more capable models due to the
    precision and reasoning required for correct responses.

    Args:
        text: The query text to analyze.
        config: Analysis configuration containing code/math indicators.

    Returns:
        ComplexitySignal with score from 0.0 (no code/math) to 1.0 (heavy).
    """
    # Get configured keyword lists for code and math detection
    keywords = config.domain_keywords

    # Check for code block fences (strongest code indicator)
    has_code_block = "```" in text

    # Count code indicator matches in the text
    code_indicators_found = sum(
        1 for indicator in keywords.code_indicators
        if indicator.lower() in text.lower()
    )

    # Count math indicator matches in the text
    math_indicators_found = sum(
        1 for indicator in keywords.math_indicators
        if indicator.lower() in text.lower()
    )

    # Check for mathematical notation patterns (equations, symbols)
    has_math_notation = bool(re.search(
        r"[+\-*/=<>≤≥≠∑∫∂√π].*[+\-*/=<>≤≥≠∑∫∂√π]|"  # Multiple math symbols
        r"\b\d+\s*[+\-*/^]\s*\d+\b|"  # Arithmetic expressions
        r"[a-z]\s*\(\s*[a-z]\s*\)",  # Function notation f(x)
        text,
    ))

    # Calculate code presence score component
    code_score = 0.0
    if has_code_block:
        # Code blocks are the strongest indicator of code content
        code_score = 0.8
    elif code_indicators_found >= 3:
        # Multiple code keywords suggest programming context
        code_score = 0.6
    elif code_indicators_found >= 1:
        # Few code keywords suggest light programming context
        code_score = 0.3

    # Calculate math presence score component
    math_score = 0.0
    if has_math_notation and math_indicators_found >= 2:
        # Both notation and keywords indicate heavy math content
        math_score = 0.8
    elif math_indicators_found >= 3:
        # Multiple math keywords suggest mathematical context
        math_score = 0.6
    elif has_math_notation or math_indicators_found >= 1:
        # Light math presence
        math_score = 0.3

    # Take the maximum of code and math scores (they're independent signals)
    combined_score = max(code_score, math_score)

    # Build explanation with detection details
    explanation = (
        f"Code indicators: {code_indicators_found} "
        f"(code_block={'yes' if has_code_block else 'no'}), "
        f"Math indicators: {math_indicators_found} "
        f"(notation={'yes' if has_math_notation else 'no'})"
    )

    # Return the code/math presence complexity signal
    return ComplexitySignal(
        name="code_math_presence",
        score=min(1.0, max(0.0, combined_score)),
        explanation=explanation,
    )


def score_multi_step_reasoning(text: str, config: AnalysisConfig) -> ComplexitySignal:
    """Score query complexity based on indicators of multi-step reasoning needs.

    Queries requiring multiple reasoning steps, comparisons, or sequential
    analysis are more complex than single-step factual lookups.

    Args:
        text: The query text to analyze.
        config: Analysis configuration containing multi-step indicator phrases.

    Returns:
        ComplexitySignal with score from 0.0 (single-step) to 1.0 (multi-step).
    """
    # Convert to lowercase for case-insensitive matching
    text_lower = text.lower()
    # Get the configured list of multi-step reasoning indicators
    indicators = config.domain_keywords.multi_step_indicators

    # Count how many multi-step indicator phrases are present
    matches_found = sum(
        1 for indicator in indicators if indicator.lower() in text_lower
    )

    # Check for numbered or lettered list patterns (1. 2. 3. or a) b) c))
    has_numbered_list = bool(re.search(r"\b\d+\.\s|\b[a-e]\)\s", text))

    # Check for conjunction chains indicating sequential requirements
    has_conjunction_chain = bool(re.search(
        r"\b(and|then|also|additionally|moreover|furthermore)\b.*"
        r"\b(and|then|also|additionally|moreover|furthermore)\b",
        text_lower,
    ))

    # Count question marks (multiple questions = multi-step)
    question_count = text.count("?")

    # Calculate base score from indicator matches
    if matches_found == 0:
        score = 0.0
    elif matches_found <= 2:
        # Few indicators suggest some multi-step reasoning
        score = 0.4
    elif matches_found <= 4:
        # Several indicators suggest moderate multi-step reasoning
        score = 0.6 + 0.05 * (matches_found - 2)
    else:
        # Many indicators suggest complex multi-step reasoning
        score = min(1.0, 0.7 + 0.06 * (matches_found - 4))

    # Boost score for additional structural complexity indicators
    if has_numbered_list:
        score = min(1.0, score + 0.15)
    if has_conjunction_chain:
        score = min(1.0, score + 0.1)
    if question_count >= 3:
        score = min(1.0, score + 0.15)
    elif question_count >= 2:
        score = min(1.0, score + 0.1)

    # Build explanation with match details
    explanation = (
        f"Multi-step indicators: {matches_found}, "
        f"numbered_list={'yes' if has_numbered_list else 'no'}, "
        f"conjunction_chain={'yes' if has_conjunction_chain else 'no'}, "
        f"question_marks={question_count}"
    )

    # Return the multi-step reasoning complexity signal
    return ComplexitySignal(
        name="multi_step_reasoning",
        score=min(1.0, max(0.0, score)),
        explanation=explanation,
    )
