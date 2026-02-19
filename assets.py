import re
import nltk
from nltk.corpus import stopwords, wordnet
from bs4 import BeautifulSoup, Comment
from nltk.stem import PorterStemmer
import numpy as np
import math
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

def compute_tf(tokens):
    tf = {}
    total = len(tokens)
    for i in range(len(tokens)):
        if tokens[i] in tf:
            tf[tokens[i]] += 1
        else:
            tf[tokens[i]] = 1

    #for t in tf:
        #tf[t] = tf[t] / total
    return tf #returns dict containing tf score for every term

def sim(q, doc):
    return np.dot(q, doc)

def avg(arr):
    return sum(arr) / len(arr)

def readFile(filename):
    with open(filename, "r", encoding="utf-8") as f:
        f_content = f.read()

    soup = BeautifulSoup(f_content, "html.parser") #Parse HTML

    comments = soup.find_all(string=lambda text: isinstance(text, Comment))

    collected_content = []

    for comment in comments:
        #Look for the opening comment <!-- TITLE -->
        if "TITLE" in comment and "/DESCRIPTION" not in comment:
            sibling = comment.next_sibling

            #Loop through siblings to collect content
            while sibling:
                # Stop at the closing comment <!-- /DESCRIPTION -->
                if isinstance(sibling, Comment) and "/DESCRIPTION" in sibling:
                    break

                #Collect content inside and outside tags
                if isinstance(sibling, str):
                    collected_content.append(sibling.strip())
                elif sibling.name:
                    collected_content.append(sibling.get_text(strip=True))

                sibling = sibling.next_sibling

            #Stop processing after finding the first TITLE section
            break

    #Join collected content into a single string
    content = " ".join(filter(None, collected_content))

    f.close()
    return tokenize(content) #returns list of tokens representing file

def tokenize(text):
    ps = PorterStemmer() #Stemming used to remove variants
    stop_words = stopwords.words('english')

    processed = re.sub(r'[^\w\s-]', '', text.lower()) #remove any punctuation
    processed = processed.replace('-', ' ') #substitute hyphens with whitespace
    tokens = nltk.word_tokenize(processed)

    filtered_tokens = []
    for token in tokens:
        if token not in stop_words:
            #stemmed_token = ps.stem(token)
            filtered_tokens.append(token) #adds to list

    return filtered_tokens #returns list of sanitized tokens

def normalize_scores(dict):  # Normalization of tf-idf index
    norm = math.sqrt(sum(value ** 2 for value in dict.values()))
    for t in dict:
        dict[t] /= norm

def expandQuery(query):

    terms = nltk.word_tokenize(query) #Uses built in tokenizer to avoid stemming
    expanded_terms = set(terms)

    #Adds two synonyms per term for limited expansion
    for term in terms:
        synonyms = set()
        for synset in wordnet.synsets(term):
            for lemma in synset.lemmas():
                if lemma.name() != term:  #avoid adding the original term as a synonym
                    synonyms.add(lemma.name().replace('_', ' '))
                if len(synonyms) >= 2:  #Hard Limit
                    break
            if len(synonyms) >= 2:
                break
        expanded_terms.update(synonyms)

    return ' '.join(expanded_terms) #returns as string so that it can be processed as such
