# NLP-Based Q&A Chatbot (RAG)

A terminal chatbot that answers questions about **AI, Machine Learning, Deep Learning,
NLP, Python and Data Science** using retrieval-augmented generation.

* Sentence embeddings retrieve relevant Q&A records; Groq generates a response grounded in them.
* Set `GROQ_API_KEY` to use generation; `--retrieval-only` runs without the API.
* Libraries: NLTK, spaCy, sentence-transformers, Groq, scikit-learn, Pandas, NumPy.
* Source knowledge lives in `dataset/questions.csv`.

---------------------------------------------------------------------------

## 1. Setup (VS Code terminal)

**Windows (PowerShell / VS Code terminal)**
```powershell
cd NLP_QA_CHATBOT
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
$env:GROQ_API_KEY = "your-groq-api-key"
python main.py
```
If PowerShell blocks activation, run once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

**Linux / macOS**
```bash
cd NLP_QA_CHATBOT
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
export GROQ_API_KEY="your-groq-api-key"
python main.py
```
The first run also downloads small NLTK data packages (internet needed one time).
The embedding model (`all-MiniLM-L6-v2`) is downloaded on first run. Its vectors
are cached locally in `vector_store/`; the cache is rebuilt automatically when
the dataset or configured model changes. Keep the Groq API key in an environment
variable; do not put it in source code or commit it.
In VS Code select the interpreter: `Ctrl+Shift+P` -> *Python: Select Interpreter* -> `venv`.

## 2. Run

```bash
python main.py                 # normal mode
python main.py --debug         # also prints every NLP step for each question
python main.py --threshold 0.5 # stricter confidence threshold
python main.py --retrieval-only # return stored answers without Groq
```
Commands inside the chatbot: `/help`, `/debug` (toggle NLP steps), `exit` / `quit` / `bye`.

```
You: What's ML?
Bot: Machine learning is a type of AI that learns patterns from data.
     [Similarity: 100.0% | Intent: machine_learning | Matched: "What is machine learning?"]

You: What is the capital of France?
Bot: Sorry, I don't have enough information to answer that question.
     [Similarity: 10.0% is below the threshold 40% | Closest: "Explain confusion matrix"]
```

## 3. Project structure

```
NLP_QA_CHATBOT/
├── dataset/questions.csv        446 questions, 111 unique answers, 8 intents
├── modules/
│   ├── preprocessing.py         text cleaning, normalization, lowercasing, punctuation removal
│   ├── tokenization.py          tokenization, stopword removal
│   ├── pos_tagging.py           POS tagging (spaCy)
│   ├── ner.py                   named entity recognition (spaCy + rule-based TECH entities)
│   ├── lemmatization.py         lemmatization (WordNet, POS-aware) + stemming
│   ├── pipeline.py              connects all steps above in the right order
│   ├── retriever.py             sentence embeddings + local cosine-similarity search
│   ├── answer_generator.py      Groq chat completion grounded in retrieved records
│   ├── intent_classifier.py     original TF-IDF + Logistic Regression baseline
│   ├── vectorization.py         original TF-IDF baseline
│   ├── similarity.py            original lexical similarity baseline
│   ├── spell_correction.py      typo correction + vocabulary coverage
│   ├── answer_retrieval.py      loads the CSV, returns answers
│   ├── spacy_loader.py          loads spaCy once and shares it
│   └── nltk_setup.py            downloads NLTK data when missing
├── evaluation/
│   ├── evaluate.py              retrieval accuracy and threshold sweep
│   ├── test_questions.csv       141 independent test questions (111 paraphrases + 30 out-of-scope)
│   └── report.txt               last evaluation report
├── tests/test_chatbot.py        automatic tests for retrieval and chatbot behavior
├── config.py                    threshold, weights, abbreviations, entity list ...
├── chatbot.py                   QAChatbot class: connects all modules
├── main.py                      terminal interface
└── requirements.txt
```

## 4. How it works

```
User input
 -> Validate and normalize the question
 -> Correct a likely typo using the dataset vocabulary
 -> Encode the query with sentence-transformers
 -> Compare its vector with the cached Q&A vectors
 -> Retrieve the top matching dataset rows
 -> Reject if the best similarity is below the configured threshold
 -> Send the question and retrieved Q&A context to Groq
 -> Return the generated answer and matched source
```

Each indexed item contains a dataset question, its answer, and its intent. The
embedding model converts each item and the user's query into vectors; normalized
dot product gives the cosine-similarity retrieval score. The current dataset is
small, so NumPy performs local vector search without a separate vector database.
Only the question and retrieved Q&A context are sent to Groq for generation.
With `--retrieval-only`, the chatbot returns the stored CSV answer instead.

### Role of each NLP concept

| Concept | Role in the chatbot |
|---|---|
| Text cleaning and normalization | prepare user input and standardize abbreviations |
| Tokenization, POS, NER, lemmatization | support the NLP debug view and typo-correction vocabulary |
| Spelling correction | fixes likely typos before embedding the query |
| Sentence embeddings | represent question meaning as numeric vectors |
| Cosine similarity | ranks dataset Q&A rows by closeness to the user query |
| Retrieval threshold | refuses to answer when the best match is too weak |

## 5. Evaluation

```bash
python evaluation/evaluate.py      # writes evaluation/report.txt
python -m unittest discover -s tests -v
```

The evaluation reports retrieval accuracy, rejected out-of-scope questions, and
a threshold sweep. It runs in retrieval-only mode and does not call Groq. Use
more independent test questions before choosing a final threshold; the current
test set is small.

## 6. Add new knowledge (no code change)

Open `dataset/questions.csv` and add rows - several question variations per answer:
```
question,answer,intent
What is clustering?,Clustering groups similar data points ...,machine_learning
Define clustering,Clustering groups similar data points ...,machine_learning
```
Restart the chatbot. The cached vector index is rebuilt automatically if the
dataset contents change. Add a new technical word to `TECH_ENTITIES` in
`config.py` if you want it recognised as an entity by the preprocessing pipeline.

## 7. Known limitations (good for the viva discussion)

* Dense retrieval can match paraphrases better than lexical matching, but it can
  still retrieve the wrong row; tune the threshold and evaluate with new questions.
* The LLM can still produce unsupported details; retrieved context and the
  similarity threshold reduce, but do not eliminate, that risk.
* Typo correction works for words close to a dataset word (difflib) and skips real English words.
* Groq API use requires internet access and may be subject to account rate limits
  or charges.
