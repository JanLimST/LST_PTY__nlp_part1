import os
import joblib
import numpy as np
import pandas as pd
import re
import spacy
import string

from collections import defaultdict
from nltk.lm.preprocessing import pad_sequence
from nltk.util import bigrams
from spacy.language import Language
from spacy.matcher import Matcher
from spacy.tokens import Token
from spacy.util import filter_spans


parent_dir = os.path.dirname(os.path.abspath(__file__))


def load_dict(folder_path):

    unigram_df = joblib.load(os.path.join(parent_dir, folder_path, 'full_unigram_dict.joblib'))
    bigram_df = joblib.load(os.path.join(parent_dir, folder_path, 'full_bigram_dict.joblib'))
    bigram_kn_df = joblib.load(os.path.join(parent_dir, folder_path, 'full_bigram_kn_df.joblib'))

    return unigram_df, bigram_df, bigram_kn_df
    

# --------------- Spacy setup ---------------
spacy_en_model = os.path.join(os.path.dirname(__file__), "dependency", "en_core_web_sm-3.8.0")
nlp = spacy.load(spacy_en_model)

# Create new attribute of spacy token
if not Token.has_extension("out"):
    Token.set_extension("out", default=None)

# pattern compiler
# To check url
url_pattern = re.compile(r'http\S+|www\.\S+')
# To check email
email_pattern = re.compile(r'\S+@\S+')
# To check roman number
roman_pattern = re.compile(r'^[IVXLCDM]+\.$')
# To check for number
number_pattern = re.compile(r'\d+([.,]\d+)*')


# To substitute word with specific pattern with tagging
# https://spacy.io/usage/processing-pipelines#custom-components
@Language.component("assignment_substitute")
def assignment_substitute(doc):
    
    for token in doc:

        text = token.text
        
        text = url_pattern.sub("urltagging", text)
        text = email_pattern.sub("emailtagging", text)
        text = roman_pattern.sub("romantagging", text)
        text = number_pattern.sub("numbertagging", text)

        token._.out = text
        
    return doc


# Remove the component if it already exists
if "assignment_substitute" in nlp.pipe_names:
    nlp.remove_pipe("assignment_substitute")

# Add assignment_substitute to the pipeline
nlp.add_pipe("assignment_substitute", first=True)


# Self define a tokenization method to merge tokens following selected contraction and punctuation pattern 
# https://spacy.io/usage/processing-pipelines#custom-components
@Language.component("assignment_tokenizer")
def assignment_tokenizer(doc):
    # Create the rule-based Matcher: https://spacy.io/api/matcher
    matcher = Matcher(nlp.vocab)

    # Define common contraction patterns - Not, are, have, will, would, am, is
    contraction = [
         {'IS_ALPHA': True}
        ,{'TEXT': {'IN': ["n't", "'re", "'ve", "'ll", "'d", "'m", "'s"]}}
        ]

    # Define punctuation patterns: combine alphabet or number with - or _
    punctuation = [
        {"TEXT": {"REGEX": "^[a-zA-Z0-9]+$"}}, 
        {"TEXT": {"IN": ["-", "_"]}}, 
        {"TEXT": {"REGEX": "^[a-zA-Z0-9]+$"}}
    ]

    # Add patterns to the matcher
    matcher.add("contraction", [contraction])
    matcher.add("punctuation", [punctuation])

    # Find matches in spacy doc
    matches = matcher(doc)

    # span and pattern
    initial_span = []
    for match_id, start, end in matches:
        span = doc[start:end]
        pattern = doc.vocab.strings[match_id]
        initial_span.append((span, pattern))

    # To avoid any overlapping spans trigger error, first perform filteration
    filtered_span = filter_spans([s for s, _ in initial_span])

    # Create a mapping from span to pattern
    span_pattern = {s: pattern for s, pattern in initial_span if s in filtered_span}

    # Merge the words that matched matcher patterns
    with doc.retokenize() as retokenizer:
        for span in filtered_span:
            # Get pattern name
            pattern = span_pattern[span]
            
            if pattern == "punctuation":
                # apply whitespace check only for punctuation, avoid "token - token" those have space between to merge, want only "token-token"
                if span[0].whitespace_ != "" or span[1].whitespace_ != "":
                    continue

            retokenizer.merge(span)
            merged_token = span[0]
            merged_token._.out = ''.join([t._.out for t in span])

    return doc


# Remove the component if it already exists
if "assignment_tokenizer" in nlp.pipe_names:
    nlp.remove_pipe("assignment_tokenizer")

# Add custom tokenizer of this assignment to the pipeline
nlp.add_pipe("assignment_tokenizer", last=True)


# Self define a sentence segmentation method to split sentences
@Language.component("assignment_sent_split")
def assignment_sent_split(doc):

    # Split the sentence when below characters met        
    split = {".", "!", "(", ")", "[", "]", ":", '"'}

    for token in doc[:-1]:

        if token.text in split:
            doc[token.i + 1].is_sent_start = True

    return doc        


# Remove the component if it already exists
if "assignment_sent_split" in nlp.pipe_names:
    nlp.remove_pipe("assignment_sent_split")

# Add custom sentence splitting logic of this assignment to the pipeline
nlp.add_pipe("assignment_sent_split", before="parser")


def newline_handler(text):

    # Replace newlines
    def newline_replace(match):

        newline = match.group(0)

        # If the character before the first \n is -, remove newline
        if match.start() > 0 and text[match.start() - 1] == '-':
            return ''
       
        # If first character is not - and only 1 newline, replace with single space
        elif len(newline) == 1:
            return ' '

        # If there is multiple newlines, replace as single newline
        else:
            return '\n'
    
    text_processed = re.sub(r'\n+', newline_replace, text)

    return text_processed


def unigram_creation(doc):

    # To keep original token
    intial_token = []

    # Loop token in each sentence to keep info
    for sent_id, sent in enumerate(doc.sents):
        for token_id, token in enumerate(sent):

            # Initialization
            text = token._.out
            lead_punct = ''
            trail_punct = ''

            # Keep leading punctuation separately to append back later, and remove from the text
            while text and text[0] in string.punctuation:
                lead_punct += text[0]
                text = text[1:]

            # Keep trailing punctuation separately to append back later, and remove from the text
            while text and text[-1] in string.punctuation:
                trail_punct = text[-1] + trail_punct
                text = text[:-1]

            intial_token.append({
                'sent_id': sent_id
                ,'token_id': token_id
                ,'token': text.lower() if text else token.text
                ,'pos': token.pos_
                ,'original_token': token.text
                ,'space': token.whitespace_
                ,'lead_punct': lead_punct
                ,'trail_punct': trail_punct
                ,'is_space': token.is_space
                ,'is_punct': token.is_punct
            })
    
    unigram_df = pd.DataFrame(intial_token)

    return unigram_df


# Define padding part of speech tag (POST)
front_pad_post = (-1, '<s>', 'START')
end_pad_post = (-2, '</s>', 'END')

def bigram_creation(unigram_df):

    bigram_result = []

    # Create bigram by sentence
    for sent_id, sent in unigram_df.groupby('sent_id'):

        # Get the token POST and skip space, punctuation and symbols
        tokens = [
            (row.token_id, row.token, row.pos)
            for row in sent.itertuples(index=False)
            if (
                not row.is_space
                and not row.is_punct
                and (row.pos != 'SYM' or row.pos != 'PUNCT')
            )
        ]

        # Pad sequence
        padded = pad_sequence(
            tokens
            ,n=2
            ,pad_left=True
            ,pad_right=True
            ,left_pad_symbol = front_pad_post
            ,right_pad_symbol = end_pad_post
        )

        # Generate bigrams
        for item in bigrams(padded):
            bigram_result.append({
                'sent_id': sent_id
                ,'token_id': item[0][0]
                ,'prev_token': item[0][1]
                ,'prev_pos':   item[0][2]
                ,'next_token': item[1][1]
                ,'next_pos':   item[1][2]
            })

    bigram_df = pd.DataFrame(bigram_result)

    return bigram_df


# To get count of unigram and bigram 
def get_counts(df, grouping):

    # Count group by column
    count = df.groupby(grouping).size().reset_index(name='count')

    # Sorting
    count_df = count.sort_values(by='count', ascending=False).reset_index(drop=True)

    return count_df


# To create ngram
def ngram_creation(text, task = 'input'):

    # Handle linebreak
    text_processed = newline_handler(text)
    
    # Use spacy pipeline to tokenize and perform substitution
    doc = nlp(text_processed)

    # Processed text
    processed_text = ''.join([token._.out.lower() + token.whitespace_ for token in doc])

    # Create unigram of the input sequence
    seq_unigram_df = unigram_creation(doc)

    # Create bigram of the input sequence
    seq_bigram_df = bigram_creation(seq_unigram_df)

    # Exclude space, punctuation and symbols when counting unigram frequency 
    clean_unigram_df = seq_unigram_df[
        (~seq_unigram_df['is_space']) & 
        (~seq_unigram_df['is_punct']) & 
        (seq_unigram_df['pos'] != 'SYM') &
        (seq_unigram_df['pos'] != 'PUNCT')
    ]

    # Create unigram and bigram count, grouping by selected column
    unigram_count_df = get_counts(clean_unigram_df, ['token', 'pos'])
    bigram_count_df = get_counts(seq_bigram_df, ['prev_token', 'prev_pos', 'next_token', 'next_pos'])

    if task == 'training':
        return processed_text, unigram_count_df, bigram_count_df
    else:
        return processed_text, seq_unigram_df, seq_bigram_df


# To decide row that skip, for RWE or NWE processing
def to_skip(uni_df, bi_df):

    # Merge unigram and bigram. Bigram kept all the original token while unigram is subset of it
    merged_df = pd.merge(
        uni_df
        ,bi_df
        ,on=['sent_id', 'token_id']
        ,how='outer'
        ,indicator=True
    )

    # Setting up skip column value condition
    conditions = [
        # If prev_token contains <s> which is start of the sentence, value = 2
        merged_df['prev_token'].str.contains('<s>', na=False, regex=False)
        # If the record is not found from both side, value = 1
        ,merged_df['_merge'] != 'both'
        # If the token value contains 'numbertagging', value = 1
        ,merged_df['prev_token'].str.contains('numbertagging', na=False)
    ]

    choices = [2, 1, 1]

    # Create column skip
    merged_df['skip'] = np.select(conditions, choices, default=0)

    # Keep columns that needed only        
    final_df = merged_df[['sent_id', 'token_id', 'original_token', 'space', 'lead_punct', 'trail_punct', 'prev_token', 'prev_pos', 'next_token', 'next_pos', 'skip']]

    return final_df


#To check if its real word in dictionary
def real_word_check(input_df, dict_df):

    # Drop duplicates
    valid_tokens = set(dict_df['token'].dropna())

    # Add padding
    valid_tokens.add('<s>')
    valid_tokens.add('</s>')

    # Check if input token available in dictionary
    input_df['real_word'] = np.where(
        input_df['skip'] == 1
        ,np.nan
        ,input_df['prev_token'].isin(valid_tokens)
    )
    
    return input_df


# Keyboard Proximity 
# Define nearby keys on keyboards
nearby_keys = {'a': ['q', 'w', 's', 'z'] 
            ,'b': ['v', 'g', 'h', 'n']
            ,'c': ['x', 'd', 'f', 'v']
            ,'d': ['s', 'e', 'r', 'f', 'c', 'x']
            ,'e': ['w', 's', 'd', 'r', '3', '4']
            ,'f': ['d', 'r', 't', 'g', 'v', 'c']
            ,'g': ['f', 't', 'y', 'h', 'b', 'v']
            ,'h': ['g', 'y', 'u', 'j', 'n', 'b']
            ,'i': ['u', 'j', 'k', 'o', '8', '9']
            ,'j': ['h', 'u', 'i', 'k', 'm', 'n']
            ,'k': ['j', 'i', 'o', 'l', 'm', ',']
            ,'l': ['k', 'o', 'p', ';', ',', '.']
            ,'m': ['n', 'j', 'k', ',']
            ,'n': ['b', 'h', 'j', 'm']
            ,'o': ['i', 'k', 'l', 'p', '9', '0']
            ,'p': ['o', 'l', '0', '-', '[', ';']
            ,'q': ['w', 'a', '1', '2']
            ,'r': ['e', 'd', 'f', 't', '4', '5']
            ,'s': ['a', 'w', 'e', 'd', 'x', 'z']
            ,'t': ['r', 'f', 'g', 'y', '5', '6']
            ,'u': ['y', 'h', 'j', 'i', '7', '8']
            ,'v': ['c', 'f', 'g', 'b']
            ,'w': ['q', 'a', 's', 'e', '2', '3']
            ,'x': ['z', 's', 'd', 'c']
            ,'y': ['t', 'u', 'h', 'g', '6', '7']
            ,'z': ['a', 's', 'x']
            ,'1': ['q']
            ,'2': ['q', 'w']
            ,'3': ['w', 'e'] 
            ,'4': ['e', 'r'] 
            ,'5': ['r', 't'] 
            ,'6': ['t', 'y'] 
            ,'7': ['y', 'u'] 
            ,'8': ['u', 'i'] 
            ,'9': ['i', 'o'] 
            ,'0': ['o', 'p'] 
            ,'-': ['p', '0'] 
            ,'[': ['p']
            ,';': ['l', 'p']
            ,',': ['k', 'l', 'm']}

# To check if a key is a nearby key
def is_nearby_keys(observed_char, candidate_char):
    if observed_char not in nearby_keys:
        return False
    return candidate_char in nearby_keys[observed_char]


# Visual Similarity
# Define keys that looks similar on keyboards
visual_similar_keys = {'O': ['0']
                       ,'0': ['O']
                       ,'I': ['1', 'L']
                       ,'1': ['I', 'L']
                       ,'L': ['I', '1']
                       ,'Z': ['2']
                       ,'2': ['Z']
                       ,'S': ['5']
                       ,'5': ['S']
                       ,'B': ['8']
                       ,'8': ['B']
                       ,'G': ['6']
                       ,'6': ['G']
                       ,'Q': ['9']
                       ,'9': ['Q']
                       ,'A': ['4']
                       ,'4': ['A']}

# to check if a key are visually similar
def is_visually_same_keys(observed_char, candidate_char):
    observed_char = observed_char.upper()
    candidate_char = candidate_char.upper()
    if observed_char not in visual_similar_keys:
        return False
    return candidate_char in visual_similar_keys[observed_char]


# Create Edit Distance Calculation with enhance costing version and optimized memory by keeping latest calculated result only
def enhanced_min_edit_distance(observed_string, candidate_string):

    # Ensure candidate_string is shorter for memory optimization
    if len(observed_string) < len(candidate_string):
        string1, string2 = candidate_string, observed_string
    else:
        string1, string2 = observed_string, candidate_string

    len_string1 = len(string1)
    len_string2 = len(string2)

    cost_insertion = 1
    cost_deletion = 1
    cost_transposition = 1
    cost_substitution = 1
    cost_substitution_nearbyKey = 0.5
    cost_substitution_visualSimilarity = 0.5

    firstWordTransposition = False
    lastWordTransposition = False

    # DP rows
    prev_prev_row = None
    prev_row = [j * cost_insertion for j in range(len_string2 + 1)]

    for i in range(1, len_string1 + 1):
        curr_row = [i * cost_deletion]

        for j in range(1, len_string2 + 1):

            observed_char = string1[i - 1]
            candidate_char = string2[j - 1]

            if observed_char == candidate_char:
                sub_cost = 0
            elif is_nearby_keys(observed_char, candidate_char):
                sub_cost = cost_substitution_nearbyKey
            elif is_visually_same_keys(observed_char, candidate_char):
                sub_cost = cost_substitution_visualSimilarity
            else:
                sub_cost = cost_substitution

            val = min(
                # insertion
                curr_row[j - 1] + cost_insertion
                # deletion
                ,prev_row[j] + cost_deletion
                # substitution
                ,prev_row[j - 1] + sub_cost
                )           

            if (prev_prev_row is not None and i > 1 and j > 1 and string1[i-1] == string2[j-2] and string1[i-2] == string2[j-1]):
                if i == 2 and j == 2:
                    firstWordTransposition = True
                if i == len_string1 and j == len_string2:
                    lastWordTransposition = True
                val = min(val, prev_prev_row[j - 2] + cost_transposition)

            curr_row.append(val)

        prev_prev_row = prev_row
        prev_row = curr_row

    # Additional penalties given first and last character mismatch
    cost_firstWordMismatch = 1 if string1[0] != string2[0] and not firstWordTransposition else 0
    cost_lastWordMismatch = 1 if string1[-1] != string2[-1] and not lastWordTransposition else 0

    return prev_row[-1] + cost_firstWordMismatch + cost_lastWordMismatch


# To select noisy channel candidates
def noisy_candidate(input_df, dict_df):

    # Get unique candidates list and length from unigram
    dict_cand = dict_df['token'].dropna().drop_duplicates().values
    cand_lens = defaultdict(list)

    for word in dict_cand:
        cand_lens[len(word)].append(word)

    # Get unique inputs only
    unique_input = (input_df['real_word'] == True) & (input_df['skip'] == 0)
    unique_df = input_df.loc[unique_input, 'prev_token'].unique()

    # To cache calculation and calculate for unique tokens only
    cand_cache = {}
    
    for token in unique_df:
        
        token_len = len(token)
        
        candidate = []
        for length in cand_lens:
            # Restrict only len difference between 2
            if abs(length - token_len) <= 2:
                candidate.extend(cand_lens[length])

        if len(candidate) == 0:
            cand_cache[token] = []
            continue

        # Calculate edit distance
        cost = [
            (
                cand
                , enhanced_min_edit_distance(token, cand)
                ) 
            for cand in candidate
        ]
                    
        # Sort the cost
        cost.sort(key=lambda x: x[1])

        top_cand = cost[:6]

        # Convert cost to probablity
        top_cand = [(cand, np.exp(-cost)) for cand, cost in top_cand]

        cand_cache[token] = top_cand

    ns_cand = input_df.loc[unique_input, 'prev_token'].map(cand_cache)

    input_df.loc[unique_input, 'noisy_candidate'] = ns_cand

    return input_df


# Language model probability using Kneser-Ney Smoothing 
def kn_smoothing_prob(bigram_df):

    # Aggregate and drop post
    bigram_prob = bigram_df.groupby(['prev_token', 'next_token'], as_index=False)['count'].sum()

    # N1+(., wi): Number of unique left contexts that preceed wi
    unique_preceed = bigram_prob.groupby('next_token')['prev_token'].nunique().reset_index(name='unique_preceed')

    # N1+(.,.) = Total number of unique bigrams types
    total_unique_bigram_types = len(bigram_prob)

    # Merge to get unique_preceed
    bigram_prob = bigram_prob.merge(unique_preceed, on='next_token', how='left')

    # Calculate p_cont
    bigram_prob['p_cont'] = bigram_prob['unique_preceed'] / total_unique_bigram_types

    # Discount
    d = 0.75

    # N1+(wi-1, .): Number of unique continuations following wi-1
    unique_cont = bigram_prob.groupby('prev_token')['next_token'].nunique().reset_index(name='unique_cont')

    # Merge to get unique_cont
    bigram_prob = bigram_prob.merge(unique_cont, on='prev_token', how='left')

    # C(wi-1): Count of previous word
    bigram_prob['count_prev'] = bigram_prob.groupby('prev_token')['count'].transform('sum')

    # Calculate lambda
    bigram_prob['lambda'] = (d / bigram_prob['count_prev']) * bigram_prob['unique_cont']

    # discounted bigram
    bigram_prob['discounted_prob'] = np.maximum(bigram_prob['count'] - d, 0) / bigram_prob['count_prev']

    # Kneser-Ney Smoothing
    bigram_prob['kn_prob'] = bigram_prob['discounted_prob'] + (bigram_prob['lambda'] * bigram_prob['p_cont'])
   
    return bigram_prob


# To calculate input token language model probability 
def prior_prob(ns_cand_df, bigram_kn_df, lambda_lookup, p_cont_lookup, prev_token, next_token):

    # To find if the previous and next token pair available in Kneser dict
    kn_df = ns_cand_df[[prev_token, next_token]].merge(
            bigram_kn_df[['prev_token', 'next_token', 'kn_prob']]
            ,left_on=[prev_token, next_token]
            ,right_on = ['prev_token', 'next_token']
            ,how='left'
        )
    
    # Look for prev_token lambda, if not found then return min lambda
    lambda_val = ns_cand_df[prev_token].map(lambda_lookup).fillna(bigram_kn_df["lambda"].min())

    # Look for next_token p_cont values, if not found then return min p_cont
    p_cont_val = ns_cand_df[next_token].map(p_cont_lookup).fillna(bigram_kn_df["p_cont"].min())
    
    # Calculate Kneser-Ney Smoothing probability based on lambda and p_cont only
    kn_prob = lambda_val * p_cont_val

    # Create new column kn_prob which is Kneser-Ney Smoothing probability
    final = kn_df['kn_prob'].where(kn_df['kn_prob'].notna(), kn_prob.values)
    final.index = ns_cand_df.index

    return final


# Sort noisy channel candidate suggestion
def cand_sort(row, top_n):

    # Keep the original token
    ori = row['prev_token']

    # Remove original token from candidate
    cand = [token for token in row['candidates'] if token != ori]

    # Keep only top n -1
    top_cand = cand[:top_n-1]

    # Include the input token itself
    top_cand.append(ori) 

    return tuple(top_cand)

    
# To provide RWE suggestion
def rwe_suggestion(df, bigram_kn_df, top_n = 4):

    # Will expand tuples into rows, before that, get the previous token and next token of the original token which needed for language model probability
    # skip linebreak from shifting otherwise previous or next context would be space
    not_space_comma = (
        df['original_token'].str.strip().ne('')
        & df['original_token'].str.strip().ne(',')
    )

    df.loc[not_space_comma, 'prev_context'] = df.loc[not_space_comma, 'prev_token'].shift(1).fillna('<s>')
    df.loc[not_space_comma, 'next_context'] = df.loc[not_space_comma, 'prev_token'].shift(-1).fillna('</s>')

    # Expand tuples into rows and process only non-blank rows
    ns_cand_df = df.explode('noisy_candidate').dropna(subset=['noisy_candidate'])

    # Get the candidate and its channel probablity
    cand_info = pd.DataFrame(ns_cand_df['noisy_candidate'].tolist(), index=ns_cand_df.index)

    if not cand_info.empty:
        ns_cand_df['candidate'] = cand_info[0]
        ns_cand_df['channel_prob'] = cand_info[1]
    else:
        ns_cand_df['candidate'] = None
        ns_cand_df['channel_prob'] = None

    # Create a lookup of each prev_token to search lambda part of Kneser-Ney Smoothing probablity
    lambda_lookup = (
        bigram_kn_df[['prev_token', 'lambda']]
        .drop_duplicates('prev_token')
        .set_index('prev_token')['lambda']
    )

    # Create a lookup of each next_token to search p_cont part of Kneser-Ney Smoothing probablity
    p_cont_lookup = (
        bigram_kn_df[['next_token', 'p_cont']]
        .drop_duplicates('next_token')
        .set_index('next_token')['p_cont']
    )

    # language model prior priority
    # Calculate language model prior priority p(candidate|prev)
    ns_cand_df['prev_prior_prob'] = prior_prob(ns_cand_df, bigram_kn_df, lambda_lookup, p_cont_lookup, 'prev_context', 'candidate')

    # Calculate language model prior priority p(next|candidate)
    ns_cand_df['next_prior_prob'] = prior_prob(ns_cand_df, bigram_kn_df, lambda_lookup, p_cont_lookup, 'candidate', 'next_context')

    # Calculate noisy channel probability
    ns_cand_df['nc_prob'] = ns_cand_df['channel_prob'] * (ns_cand_df['prev_prior_prob'] * ns_cand_df['next_prior_prob'])

    # Sorting noisy channel candidate suggestion
    ns_cand_df = ns_cand_df.sort_values(
        by=['sent_id', 'token_id', 'nc_prob'], 
        ascending=[True, True, False]
    )

    # Ranking the candidate
    ns_cand_df['rank'] = ns_cand_df.groupby(['sent_id','token_id'])['nc_prob'].rank(method='first', ascending=False).astype(int)

    # Aggregate the suggestion of same token into a single row tuple
    top_suggestion = (
        ns_cand_df[ns_cand_df['rank'] <= top_n]
        .groupby(['sent_id', 'token_id'])
        .agg(
            prev_token=('prev_token', 'first'),
            candidates=('candidate', lambda x: tuple(x))
        )
        .reset_index()
    )

    # Initialize rew_suggestion
    top_suggestion['rwe_suggestion'] = None

    # only provide suggestion if there is candidate or the highest probablity candidate is not the original token itself
    valid_suggest = (
        top_suggestion['candidates'].str.len().gt(0) &
        (top_suggestion['candidates'].str[0] != top_suggestion['prev_token'])
    )

    # Sort candidates and assign to rwe_suggestion accordingly
    top_suggestion.loc[valid_suggest, 'rwe_suggestion'] = (top_suggestion[valid_suggest].apply(lambda row: cand_sort(row, top_n), axis=1))

    # Merge to the initial df to get the RWE suggestion
    df = df.merge(
        top_suggestion[['sent_id', 'token_id', 'rwe_suggestion']],
        on=['sent_id', 'token_id'],
        how='left'
    )

    # Align the case with original token
    df['rwe_suggestion'] = df.apply(
        lambda row: tuple(
            row['lead_punct']
            + (
                cand.upper() if row['original_token'].isupper()
                else cand.capitalize() if row['original_token'][0].isupper()
                else cand
            )
            + row['trail_punct']
            for cand in row['rwe_suggestion']
        ) if isinstance(row['rwe_suggestion'], tuple) else row['rwe_suggestion'],
        axis=1
    )

    return df


# To provide NWE suggestion
def nwe_suggestion(input_df, dict_df, top_n = 3):

    # Get the existing and next POST of each token from bigram, group tokens into same list by the POST
    bigram_post = (
        dict_df
        .groupby(['prev_pos', 'next_pos'])['prev_token']
        .unique()
        .apply(list)
        .to_dict()
    )

    # Initialize a candidate list
    candidate_list = []
    candidate = dict_df['prev_token'].unique().tolist()

    # Loop the input token
    for index, row in input_df.iterrows():

        # Initialize a cost list
        cost_list = []

        # Get POS of token and next token
        pos_info = (row['prev_pos'], row['next_pos'])

        # Skip if real word
        if row['real_word'] != False:
            candidate_list.append(None)
            
        else:
            for token in candidate:

                # Calculate minimum edit distance
                cost = enhanced_min_edit_distance(row['prev_token'], token)

                # Check if bigram POST matched 
                if token in bigram_post.get(pos_info, []):
                    pos_match = 1
                else:
                    pos_match = 0

                cost_list.append((token, cost, pos_match))
            
            # Sort the cost
            cost_list.sort(key=lambda x: (x[1], x[2]))

            # Select top candidates including the input itself
            top_cand = cost_list[:top_n]

            # Include the input token itself
            top_cand.append((row['prev_token'], 0, 1))

            # Append only the candidate
            candidate_list.append(tuple(t[0] for t in top_cand))

    input_df['nwe_suggestion'] = candidate_list

    # Preserve the case
    input_df['nwe_suggestion'] = input_df.apply(
        lambda row: tuple(
            cand.upper() if row['original_token'].isupper()
            else cand.capitalize() if row['original_token'][0].isupper()
            else cand
            for cand in row['nwe_suggestion']
        ) if isinstance(row['nwe_suggestion'], tuple) else row['nwe_suggestion'],
        axis=1
    )
    
    return input_df


# Spelling check pipeline
def spell_check_pipeline(input, unigram_dict, bigram_dict, bigram_kn_df):

    # Preprocess input
    input_text, input_unigram_df, input_bigram_df = ngram_creation(input)

    # Deciding row item to skip for analysis
    to_skip_df = to_skip(input_unigram_df, input_bigram_df)

    # real word check
    rw_check_df = real_word_check(to_skip_df, unigram_dict)

    # Generate candidate from minimum edit distance for noisy channel usage
    ns_cand_df = noisy_candidate(rw_check_df, unigram_dict)

    # Provide real word error suggestions
    rwe_df = rwe_suggestion(ns_cand_df, bigram_kn_df)

    # Provide non-word error suggestions using minimum edit distance and bigram POST
    final_df = nwe_suggestion(rwe_df, bigram_dict)

    return final_df
