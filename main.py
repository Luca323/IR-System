from assets import *
import os

docs = {} #Index of docs referenced by an integer key
tf_idf_index = {} #2-D index using the docs integer as a primary key as well as each term as secondary
df_index = {} #Entire vocab is stored here with each term as a key and the count stored as a value

def main():
    print("\n")

    query = input("Please enter a search query: ") #Take user input

    processedQuery = processQuery(query) #Process it into tokens

    if processedQuery == -1: #If query has no matches, the program ends
        print("No Results Found")
        return 0
    elif query == "exit":
        return -1
    elif query == "test": #Test value
        print(tf_idf_index)
        return 0

    simScores = getVectors(processedQuery) #Stores each document as a vector of tf-idf scores that are present in the query

    x = []
    for v in processedQuery:
        x.append(processedQuery[v]) #

    for i in range(len(simScores)):
        simScores[i] = sim(x, simScores[i]) #Creates dictionary of docs and similarity scores
    matches = rankMatches(simScores)

    for i in range(len(matches)):
        print(i+1, matches[i]) #Prints out the top 10 most similar documents

    return 1


def processQuery(query):
    print("QUERY RECEIVED...")
    query = tokenize(query)
    c = 0

    for t in query: #sanitizes the query by not searching for terms that do not exist
        if t not in df_index.keys():
            query.remove(t)

    if len(query) == 0: #Query throws -1 value if no relevant terms exist
        return -1

    ti_query = compute_tf(query)
    for t in ti_query:
        if t in df_index.keys():
            ti_query[t] = (1 + math.log(ti_query[t])) * math.log(len(docs) / (df_index[t]))
            #TF-IDF calculation of each term in the query

    normalize_scores(ti_query)
    return ti_query

def getVectors(query):
    new = {}  #dictionary to store document indices and their matching tf-idf scores

    for i in range(len(tf_idf_index)):
        hold = []
        for t in query.keys():
            #check if the term exists in the document's tf-idf index, if so, append its value, otherwise append 0
            hold.append(tf_idf_index[i].get(t, 0))
        new[i] = hold  #add the list of tf-idf scores for the current document to the dictionary

    return new

def rankMatches(s_matrix):
    #sort the items of the dictionary by value in descending order
    sorted_items = sorted(s_matrix.items(), key=lambda item: item[1], reverse=True)

    #retrieves the top 10 document ids
    matches = [key for key, value in sorted_items[:10]]

    for i in range(len(matches)):
        matches[i] = docs[matches[i]] #Retrieves document names by ID

    return matches

def finalize_tf_idf():
    print("CREATING TF-IDF INDEX...")
    for i in range(len(tf_idf_index)):
        for t in tf_idf_index[i]:
            tf_idf_index[i][t] = (1 + math.log(tf_idf_index[i][t])) * math.log(len(docs) / df_index[t])
            #Equation for calculating tf-idf = (1 + log tf(t,d)) * log(N/df(t))

    enhance_tf_idf() #Call enhancement function
    for i in range(len(tf_idf_index)):
        normalize_scores(tf_idf_index[i])

def enhance_tf_idf():
    #Reads metadata
    for i in range(len(docs)):
        metadata = []
        with open(docs[i], "r", encoding="utf-8") as f:
            f_content = f.read()

        soup = BeautifulSoup(f_content, "html.parser")

        comments = soup.find_all(string=lambda text: isinstance(text, Comment))

        for comment in comments:
            if "GAME INFO" in comment and "/GAME INFO" not in comment:
                sibling = comment.next_sibling
                collected_content = []  #Collect content between GAME INFO comments

                while sibling:
                    if isinstance(sibling, Comment) and "/GAME INFO" in sibling:
                        break

                    #Extract text from strings and elements
                    if isinstance(sibling, str):
                        collected_content.append(sibling.strip() + " ")  #Adds extra whitespace to prevent terms joining
                    elif sibling.name:
                        nested_text = " ".join(sibling.stripped_strings)
                        collected_content.append(nested_text + " ")

                    sibling = sibling.next_sibling

                content = " ".join(filter(None, collected_content))
                #Combine into single string to allow use of 'tokenize' function

        terms = tokenize(content)

        for t in terms:
            if t in tf_idf_index[i].keys():
                tf_idf_index[i][t] *= 2  #Multiplies weight by 5 to give excessive weight to values
                df_index[t] += 1

            else:
                values = [value for value in tf_idf_index[i].values()]
                #print(values)
                tf_idf_index[i][t] = avg(values) * 2  #sets a high weight for new terms that don't exist
                df_index[t] = 1


def compute_scores():
    print("READING FILES...")
    for i in range(len(docs)): #len(docs) to parse through all documents
        tokens = readFile(docs[i])
        #Tokenize the current document and convert it to a set of unique tokens
        unique_tokens = set(tokens)

        for token in unique_tokens:
            #Increment the document frequency for each unique token
            df_index[token] = df_index.get(token, 0) + 1
        tf_idf_index[i] = compute_tf(tokens)

    finalize_tf_idf()

def initialize(): #Reads CSV and puts titles in 'docs' index
    print("INITIALIZING...")
    data = os.listdir('videogames')
    data.remove(data[0])
    for i in range(0, len(data)):
        docs[i] = "videogames/"+data[i]

initialize()
compute_scores()

while main() != -1: #Permanently loops the search engine
    continue

