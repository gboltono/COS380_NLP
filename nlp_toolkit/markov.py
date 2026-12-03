import numpy as np

def build_vocabulary(train_tokens):
    vocabulary = {"<UNK>": 0}  # Initialize vocabulary with <UNK> token
    for document in train_tokens:
        for token in document:
            if token not in vocabulary:
                vocabulary[token] = len(vocabulary)
    return vocabulary            
def tokens_to_indices(tokens, word_to_index):
    indices = []
    for token in tokens:
        if token not in word_to_index:
            token = "<UNK>"
        indices.append(word_to_index[token])
    return indices

def compute_class_priors(y_train):
    probs = {}
    for label in y_train:
        count = y_train.count(label)
        probs[label] = count / len(y_train)
    return probs
def itojcount(sequences, i, j):
    count = 0
    pass
    for k in range(len(sequences)):
        sequence = sequences[k]
        for l in range(len(sequence)-1):
            if sequence[l] == i and sequence[l+1] == j:
                count += 1
    return count

def count_markov_events(sequences, vocab_size=3):
    c_i = np.zeros(vocab_size, dtype=int)
    c_ij = np.zeros((vocab_size, vocab_size), dtype=int)
    for i in range(len(sequences)):
        sequence = sequences[i]
        c_i[sequence[0]] += 1  # Count the first token in the sequence
        for j in range(len(sequence)-1):
            sequence_current = sequence[j]
            sequence_next = sequence[j+1]
            c_ij[sequence_current][sequence_next] += 1  # Count the transition
    return c_i, c_ij
    
def build_markov_model(train, vocab_size):
    init_probs = np.zeros(vocab_size, dtype=float)
    trans_probs = np.zeros((vocab_size, vocab_size), dtype=float)
    c_i, c_ij = count_markov_events(train, vocab_size)
    linecount = len(train)
    for i in range(vocab_size):
        trans_count_sum = c_ij[i].sum()
        init_probs[i] = (c_i[i] + 1) / (linecount + vocab_size)
        for j in range(vocab_size):
            trans_probs[i][j] = (c_ij[i][j] + 1) / (trans_count_sum + vocab_size)
    return np.log(init_probs), np.log(trans_probs)

def sequence_log_probability(sequence, log_pi, log_A):
    log_prob = log_pi[sequence[0]]  # Start with the initial probability of
    thesum = 0
    for i in range(len(sequence)-1):
        thesum += log_A[sequence[i]][sequence[i+1]]
    log_prob += thesum
    return log_prob

def predict_one(sequence, models, prior):
    #score(author) = log P(line | author) + log P(author)
    pass