def levenshtein_distance(s1, s2):
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)

    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    
    return previous_row[-1]

def compute_cer(predictions, targets):
    """
    Computes Character Error Rate.
    Args:
        predictions: List of strings
        targets: List of strings
    """
    total_dist = 0
    total_len = 0
    
    for pred, target in zip(predictions, targets):
        dist = levenshtein_distance(pred, target)
        total_dist += dist
        total_len += len(target)
        
    return total_dist / total_len if total_len > 0 else 0.0