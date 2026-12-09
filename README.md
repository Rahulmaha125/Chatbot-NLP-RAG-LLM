# NLP-Based Q&A Chatbot (Phase 1)

A terminal chatbot that answers questions about **AI, Machine Learning, Deep Learning,
NLP, Python and Data Science** using **only traditional NLP + Machine Learning**.

* No LLM, no external AI API, no RAG, no vector database, no generative AI.
* Libraries: NLTK, spaCy, scikit-learn, Pandas, NumPy.
* All answers live in `dataset/questions.csv` - nothing is hard-coded in the code.

---------------------------------------------------------------------------

## 1. Setup (VS Code terminal)

**Windows (PowerShell / VS Code terminal)**
```powershell
cd NLP_QA_CHATBOT
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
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
```
The first run also downloads small NLTK data packages (internet needed one time).
In VS Code select the interpreter: `Ctrl+Shift+P` -> *Python: Select Interpreter* -> `venv`.

## 2. Run

```bash
python main.py                 # normal mode
python main.py --debug         # also prints every NLP step for each question
python main.py --threshold 0.5 # stricter confidence threshold
```
Commands inside the chatbot: `/help`, `/debug` (toggle NLP steps), `exit` / `quit` / `bye`.

```
You: What's ML?
Bot: Machine learning (ML) is a branch of AI in which computers learn patterns from data ...
     [Confidence: 99.6% | Intent: machine_learning | Matched: "What is machine learning?"]

You: What is the capital of France?
Bot: Sorry, I don't have enough information to answer that question.
     [Confidence: 0.0% is below the threshold 40% | Closest: "What is artificial intelligence?"]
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
│   ├── intent_classifier.py     TF-IDF + Logistic Regression
│   ├── vectorization.py         TF-IDF vectorization
│   ├── similarity.py            cosine similarity, stem overlap, confidence score
│   ├── spell_correction.py      typo correction + vocabulary coverage
│   ├── answer_retrieval.py      loads the CSV, returns answers
│   ├── spacy_loader.py          loads spaCy once and shares it
│   └── nltk_setup.py            downloads NLTK data when missing
├── evaluation/
│   ├── evaluate.py              accuracy / precision / recall / F1, ablation, threshold sweep
│   ├── test_questions.csv       141 independent test questions (111 paraphrases + 30 out-of-scope)
│   └── report.txt               last evaluation report
├── tests/test_chatbot.py        29 automatic tests (variations, unknown questions, edge cases)
├── config.py                    threshold, weights, abbreviations, entity list ...
├── chatbot.py                   QAChatbot class: connects all modules
├── main.py                      terminal interface
└── requirements.txt
```

## 4. How it works

```
User input
 -> Text cleaning            remove URLs, symbols, extra spaces (keeps the original case)
 -> Normalization            what's -> what is, ML -> machine learning, "tf idf" -> tf-idf
 -> Tokenization             NLTK word_tokenize
 -> POS tagging + NER        spaCy (needs the original case: "Python" vs "python")
 -> Lowercasing, punctuation removal, stopword removal
 -> Lemmatization            WordNet + POS tag (models -> model, learning -> learn)
 -> Stemming                 used for the fallback keyword-overlap score
 -> Feature extraction       lemmas + one extra "ent_<word>" feature per entity
 -> Spelling correction      only for words the dataset has never seen
 -> Intent classification    TF-IDF + Logistic Regression -> probability of every intent
 -> TF-IDF vectorization     words + word pairs
 -> Cosine similarity        user question vs every dataset question (and answer text)
 -> Best question matching   highest confidence score
 -> Confidence threshold     below 0.40 -> "Sorry, I don't have enough information ..."
 -> Answer retrieval         answer text from the CSV
```

**Confidence score**

```
lexical    = 1 - (1 - cos(question, dataset question)) * (1 - 1.0 * cos(question, dataset answer))
confidence = (0.70 * lexical + 0.20 * P(intent) + 0.10 * stem_overlap) * coverage
```
* `P(intent)`  - probability that the question has the same intent as the matched dataset question
* `stem_overlap` - Dice coefficient of stems ("classify" ~ "classification")
* `coverage`  - share of the user's words that exist in the dataset; unknown words
  ("how to BAKE a CAKE using python") lower the score

Every weight is in `config.py`.

### Role of each NLP concept

| Concept | Role in the chatbot |
|---|---|
| Text cleaning | removes noise before anything else |
| Normalization | one standard form for contractions, abbreviations, phrases |
| Lowercasing | "AI", "Ai", "ai" are the same word (done after POS/NER, which need capitals) |
| Tokenization | base of all later steps |
| Stopword removal | TF-IDF focuses on topic words |
| Punctuation removal | `?`, `!` never affect matching |
| POS tagging | correct lemmas; removes useless word types |
| NER | entities (Python, TensorFlow, Google) get extra TF-IDF weight, so "What is PyTorch?" is not confused with "What is TensorFlow?"; entities are never lemmatized ("pandas" stays "pandas") |
| Lemmatization | main word-form normalization for TF-IDF |
| Stemming | fallback keyword score |
| TF-IDF | weighted numeric vectors |
| Cosine similarity | how close two questions are |
| Intent classification | topic probability used in the confidence score |
| Question similarity matching | picks the best dataset question |
| Confidence threshold | refuses to guess when unsure |

## 5. Evaluation

```bash
python evaluation/evaluate.py      # writes evaluation/report.txt
python -m unittest discover -s tests -v
```

Results on 141 independent test questions (111 unseen paraphrases + 30 out-of-scope):

| Metric | Result |
|---|---|
| Intent classifier accuracy (unseen paraphrases) | 89.2 % |
| Top-1 retrieval accuracy (in-domain, no threshold) | 86.5 % |
| Correct answer returned (threshold 0.40) | 84.7 % |
| Wrong answer returned | 4.5 % |
| Out-of-scope questions correctly rejected | 100 % |
| Overall accuracy (answers + rejections) | 87.9 % |
| Weighted precision / recall / F1 | 0.81 / 0.88 / 0.84 |
| "Should the bot answer?" precision / recall / F1 | 1.00 / 0.89 / 0.94 |

Ablation (overall accuracy at the configured threshold): TF-IDF only 78.7 % ->
+ intent 80.1 % -> + stems 80.9 % -> + answer-text matching 85.8 % -> + coverage (final) 87.9 %.

Note: the threshold and weights were tuned on this small test set, so the numbers are
slightly optimistic. Add more rows to `evaluation/test_questions.csv` for a stronger estimate.

## 6. Add new knowledge (no code change)

Open `dataset/questions.csv` and add rows - several question variations per answer:
```
question,answer,intent
What is clustering?,Clustering groups similar data points ...,machine_learning
Define clustering,Clustering groups similar data points ...,machine_learning
```
Restart the chatbot. Add a new technical word to `TECH_ENTITIES` in `config.py` if you want
it recognised as an entity.

## 7. Known limitations (good for the viva discussion)

* Matching is **lexical**: it cannot understand meaning when the user's words are completely
  different from the dataset ("how do machines understand pictures" vs "computer vision").
  Typical rejected paraphrases are listed in `evaluation/report.txt`.
* It can only answer what is in the dataset. It never generates new text.
* Typo correction works for words close to a dataset word (difflib) and skips real English words.
* These limits are exactly what **Phase 2 (RAG / embeddings)** and **Phase 3 (LLM)** will improve.
