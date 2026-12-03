import random

from pyparsing import line


def count_generation_events(tokenized_lines):
    """
    Count:
      1. initial words
      2. second words given the first word
      3. later words given the previous two words
    """
    initial_words = {}
    second_words = {}
    later_words = {}
    for line_i in range(len(tokenized_lines)):
        line = tokenized_lines[line_i]
        for word_i in range(len(line)):
            word = line[word_i]
            if word_i == 0:
                if line[0] not in initial_words:
                    initial_words[word] = 1
                else:
                    initial_words[word] += 1
            elif word_i == 1:
                if line[word_i - 1] not in second_words:
                    second_words[line[word_i - 1]] = {word: 1}
                else:
                    second_words[line[word_i - 1]][word] = second_words[line[word_i - 1]].get(word, 0) + 1
            else:
                one_prev = line[word_i - 1]
                two_prev = line[word_i - 2]
                if (two_prev, one_prev) not in later_words: 
                    later_words[(two_prev, one_prev)] = later_words[two_prev, one_prev] = {word: 1}
                else:
                    later_words[(two_prev, one_prev)][word] = later_words[(two_prev, one_prev)].get(word, 0) + 1
    return initial_words, second_words, later_words
    


def normalize_counts(counts):
    """Convert a word-count dictionary to a probability dictionary."""
    total = sum(counts.values())
    for word in counts:
        counts[word] /= total
    return counts   


def build_generation_model(tokenized_lines):
    """
    Convert the event counts into probability dictionaries.

    Return a dictionary containing:
        initial
        first_order
        second_order
    """
    initial, first, second = count_generation_events(tokenized_lines)
    return {
        "initial": normalize_counts(initial),
        "first_order": {prev: normalize_counts(next_words) for prev, next_words in first.items()},
        "second_order": {(prev1, prev2): normalize_counts(next_words) for (prev1, prev2), next_words in second.items()}
    }


def sample_word(probabilities):
    """
    Sample one word using cumulative probability boundaries.
    Do not use random.choices() or np.random.choice().
    """
    # TODO
    num = random.random()
    cumulative = 0.0
    for word, prob in probabilities.items():
        cumulative += prob
        if num < cumulative:
            return word
    return RuntimeError("Sampling failed: probabilities may not sum to 1.")


def generate_line(model, max_words=12):
    """Generate one line from the second-order Markov model."""
    line = []
    initial_prediction = sample_word(model["initial"])
    line.append(initial_prediction)
    second_word_prediction = sample_word(model["first_order"][initial_prediction])
    line.append(second_word_prediction)
    for i in range(2, max_words):
        one_prev = line[i - 1]
        two_prev = line[i - 2]
        if (two_prev, one_prev) in model["second_order"]:
            next_word_prediction = sample_word(model["second_order"][(two_prev, one_prev)])
            line.append(next_word_prediction)
        else:
            break
    if len(line) > 0:
        return " ".join(line)
    else:
        raise RuntimeError("Line generation failed: could not generate a complete line.")


def generate_poem(model, num_lines=4, max_words=12):
    """Generate several lines and return them as a list of strings."""
    poem = []
    for i in range(num_lines):
        poem.append(generate_line(model, max_words))
    return poem
