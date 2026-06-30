this is a text embedding project i made for my ai engineering internship at infobellit.

text embedding is when you turn text into number vectors so machines can compare meaning. ai systems use this for search, recommendations, and retrieval. in this demo, an embedding workflow has three main parts:

documents — these are the text chunks you want to store and search
embedding tool — this turns each text into a vector of numbers
similarity search — this compares vectors and picks the closest matches

what this project does

text_embedding_modules shows 3 different embedding tools you can use in a simple demo:

tf-idf embedding
this gives high weight to words that are important in one document but not common everywhere. good for classic keyword-heavy search baselines.

bag-of-words embedding
this turns text into vectors by counting words. good for understanding the basic idea of vectorizing text in the easiest way.

hashing embedding
this maps words into a fixed number of buckets. good when you want fast embeddings and stable memory use without storing a vocabulary.

similarity search
after we create vectors, we use cosine similarity to rank which documents are closest to a query. this is the retrieval step used in many ai apps.

how to run

from the project root folder (infobelltraining):

python3 -m text_embedding_modules.main

you will see one query run through each embedding tool and the top matching documents printed out.
