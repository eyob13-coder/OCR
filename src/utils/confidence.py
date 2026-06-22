from __future__ import annotations

import numpy as np


def compute_word_confidence(logits: np.ndarray, char_spans: list[tuple[int, int]]) -> list[float]:
    """
    Compute confidence scores for words based on model logits.
    
    If using CTC decoding, the confidence is derived by taking the 
    product of the maximum probabilities at each timestep corresponding 
    to the word, normalized by the length of the character sequence 
    to avoid penalizing longer words.
    
    Parameters
    ----------
    logits : np.ndarray
        Raw or softmax probabilities of shape (sequence_length, vocab_size).
    char_spans : list[tuple[int, int]]
        List of (start_idx, end_idx) mapping to the timestep boundaries 
        for each word.
        
    Returns
    -------
    list[float]
        List of confidence scores (0.0 to 1.0) for each word.
    """
    confidences = []
    for start, end in char_spans:
        if end <= start:
            confidences.append(0.0)
            continue
            
        # Extract logits for the word's time steps
        word_logits = logits[start:end]
        
        # Get the max probability at each timestep
        max_probs = np.max(word_logits, axis=1)
        
        # Calculate geometric mean of the probabilities
        # Geometric mean normalizes for sequence length: exp(mean(log(probs)))
        log_probs = np.log(np.clip(max_probs, 1e-10, 1.0))
        word_conf = float(np.exp(np.mean(log_probs)))
        confidences.append(word_conf)
        
    return confidences


def flag_low_confidence(words: list[dict], threshold: float = 0.7) -> list[dict]:
    """
    Flag words that fall below a certain confidence threshold.
    
    Parameters
    ----------
    words : list[dict]
        List of word dictionaries containing at least 'text', 'confidence', and 'bbox'.
    threshold : float
        The confidence threshold below which a word is flagged.
        
    Returns
    -------
    list[dict]
        A list of words that fell below the threshold.
    """
    return [w for w in words if w.get("confidence", 1.0) < threshold]
