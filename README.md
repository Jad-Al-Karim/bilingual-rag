# University of Jordan regulations: questions and answers in Arabic and English

Ask about University of Jordan regulations in Arabic or English. The app answers in the same language, names the article and shows the Arabic text it used. If its 15 documents have no answer, it should say so.

**This is a personal project, not an official university service.** Answers can be wrong, so always check the source.

It runs only on your own computer and is not deployed. I built it with the help of an AI coding assistant.

## Screenshots

**1. A question in English.** It names no degree, so the answer gives the PhD rule and the bachelor rule.

![An English question about exam review, with an answer for PhD and bachelor students](docs/screenshots/1-english-question-and-answer.png)

**2. The PhD source:** Article 30, with the quoted sentence highlighted.

![Arabic text of Article 30 of the PhD regulations, with one sentence highlighted](docs/screenshots/2-phd-source-article-30.png)

**3. The bachelor source** for the same question: Article 18.

![Arabic text of Article 18 of the bachelor regulations, with one sentence highlighted](docs/screenshots/3-bachelor-source-article-18.png)

## How it works

1. **Search:** the documents are split into passages of at most 256 tokens. The BGE-M3 model finds the 5 passages closest in meaning to the question.
2. **Answer:** Gemini (`gemini-3.5-flash-lite`) answers from these passages only, or says that it found nothing.
3. **Citation:** Gemini also copies the sentence that supports the answer. The program finds that sentence in the document and works out its article. If it cannot, it lists every article in the passage.

## Main results

I tested 50 questions: 40 that the documents answer and 10 that they do not.

| | With search | Same LLM, no search |
| --- | --- | --- |
| Correct answers | 38 of 40 | 14 of 40 |
| Said "not found" when there was no answer | 10 of 10 | 3 of 10 |

- **Search:** the 5 passages held the evidence for 38 of the 40 questions. The other 2 got a wrong "not found".
- **Who judged:** another LLM judged the answers. It gave the same correctness label as me on 30 of 30 sampled answers, but only 4 of those were not correct.
- **Faithfulness** (does the answer say only what the passages say?): 0.947, **unconfirmed**. The judge and I agreed on only 14 of 22 answers (kappa 0.13).

## What I tried and did not keep

MRR shows how high the right passage is ranked; 1 is perfect.

| Idea | What happened |
| --- | --- |
| Hybrid search (adding keyword search) | Worse on 20 new questions: MRR fell from 0.801 to 0.685 |
| Reranker (a second model reorders the passages) | MRR rose from 0.772 to 0.854 on the 40 questions, but the gain could be chance, so it failed the rule I set before the test |
| Splitting by article | Almost no change in MRR (0.772 to 0.783), and one more question missed its evidence |

## Limits

- **The scores may be too good.** The questions were drafted with AI and reviewed by me. I also used them to choose the search setup, so they are not unseen questions.
- **Faithfulness is unconfirmed:** the judge and I often disagreed.
- **Some searches miss the evidence.** Then the app says "not found" although the answer exists.
- **The documents may be out of date.** They were collected in December 2026.

## Install and run

You need Windows, Python 3.12, a Gemini API key, and several GB of free disk space. Installing took about 20 minutes on my computer. I tested it only on Windows with an NVIDIA GPU (6 GB).

In PowerShell:

```powershell
git clone https://github.com/Jad-Al-Karim/bilingual-rag.git bilingual-rag
cd bilingual-rag
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and set `GENERATOR_PROVIDER=gemini` and `GENERATOR_API_KEY=` followed by your key. The judge settings can stay empty. Never share this file.

Build the search index once (it downloads a model of about 2 GB), then start the app:

```powershell
.venv\Scripts\python.exe -m src.index --config configs/best.yaml
.venv\Scripts\python.exe -m streamlit run app.py
```

Open http://localhost:8501. The first question can take a minute, because the model must load. Your question and the passages are sent to Google's Gemini API.
