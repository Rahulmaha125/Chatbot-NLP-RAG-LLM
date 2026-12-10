"""
config.py
---------
Central place for every setting of the chatbot.
Change values here (not inside the code) to tune the chatbot.
"""

from pathlib import Path

                                                                              
            
                                                                              
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "questions.csv"
TEST_SET_PATH = BASE_DIR / "evaluation" / "test_questions.csv"
REPORT_PATH = BASE_DIR / "evaluation" / "report.txt"
VECTOR_INDEX_PATH = BASE_DIR / "vector_store" / "questions_index.npz"

                                                                              
                  
                                                                              
                                                                           
CONFIDENCE_THRESHOLD = 0.40
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RETRIEVAL_TOP_K = 3
GROQ_MODEL = "openai/gpt-oss-20b"

                                                                             
                                                         
MIN_COSINE = 0.15

NO_ANSWER_MESSAGE = "Sorry, I don't have enough information to answer that question."

                                                    
                                                                   
                                                        
                                                 
                                        
W_COSINE = 0.70
W_INTENT = 0.20
W_STEM = 0.10

                                                
                                                   
                                                                             
                                                                           
                                                           
                                                                            
ANSWER_WEIGHT = 1.0

                                                                              
                     
                                                                              
MAX_INPUT_LENGTH = 300                                                         

                                                                            
KEEP_WORDS = {"not", "no", "nor", "against", "between"}

                                                                                
EXTRA_STOPWORDS = {
    "please", "tell", "explain", "define", "describe", "mean", "meaning",
    "give", "know", "want", "would", "could", "can", "kindly", "like",
    "briefly", "simply", "exactly", "basically",
}

                                             
CONTRACTIONS = {
    "what's": "what is", "whats": "what is", "that's": "that is",
    "how's": "how is", "who's": "who is", "where's": "where is",
    "it's": "it is", "there's": "there is", "let's": "let us",
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "can't": "cannot", "won't": "will not", "isn't": "is not",
    "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "i'm": "i am", "you're": "you are", "they're": "they are",
    "we're": "we are", "i've": "i have", "you've": "you have",
    "i'd": "i would", "you'd": "you would", "i'll": "i will",
    "you'll": "you will", "shouldn't": "should not",
    "couldn't": "could not", "wouldn't": "would not",
}

                                                            
ABBREVIATIONS = {
    "ml": "machine learning",
    "dl": "deep learning",
    "ai": "artificial intelligence",
    "nlp": "natural language processing",
    "nn": "neural network",
    "cnn": "convolutional neural network",
    "rnn": "recurrent neural network",
    "lstm": "long short-term memory",
    "gan": "generative adversarial network",
    "pca": "principal component analysis",
    "eda": "exploratory data analysis",
    "ner": "named entity recognition",
    "knn": "k-nearest neighbors",
    "svm": "support vector machine",
    "llm": "large language model",
    "sklearn": "scikit-learn",
    "venv": "virtual environment",
    "env": "environment",
    "thx": "thanks",
    "ds": "data science",
    "pos": "part of speech",
    "bow": "bag of words",
    "py": "python",
    "u": "you",
    "ur": "your",
    "pls": "please",
    "plz": "please",
    "diff": "difference",
    "vs": "versus",
    "v/s": "versus",
}

                                                                                  
PHRASE_NORMALIZATION = {
    r"\btf[\s_-]?idf\b": "tf-idf",                                       
    r"\b(differ|differs|different|differently)\b": "difference",                                
}

                                                                              
                                
                                                                              
                                                                          
                                                         
TECH_ENTITIES = [
    "python", "java", "tensorflow", "pytorch", "keras", "scikit-learn",
    "pandas", "numpy", "scipy", "matplotlib", "seaborn", "nltk", "spacy",
    "jupyter", "bert", "gpt", "word2vec", "glove", "transformer",
    "transformers", "hadoop", "spark", "sql", "pip", "conda", "tf-idf",
    "xgboost", "opencv", "colab", "github", "anaconda",
]

                                                                                 
                                                                                    
                                                                             
                                                              
ENTITY_PREFIX = "ent_"

                                                                              
                                                                   
                                                                              
USELESS_POS = {"DET", "ADP", "AUX", "PRON", "CCONJ", "SCONJ", "PART",
               "PUNCT", "SPACE", "SYM"}

                                                                              
                                           
                                                                              
                                                                              
                                                                                         
SPELL_CUTOFF = 0.8
SPELL_MIN_LENGTH = 4                                                  

                                                                          
                                                                           
                                                                       
COVERAGE_POWER = 1.0

                                                                              
                            
                                                                              
TFIDF_NGRAM_RANGE = (1, 2)
INTENT_C = 10.0                                                              
RANDOM_STATE = 42

                                                                              
          
                                                                              
EXIT_COMMANDS = {"exit", "quit", "bye", "goodbye", "q"}
