# 5-minute explanation video outline

**Target: 4:40–4:55 minutes.** Practice using your own words. Start the server and load the live application before recording. Do not claim any test result not actually run.

### 0:00–0:30 — Problem and goal
"Hi, I'm Krishna Baria. I built a policy support assistant for FinBase. The problem is that users need reliable answers from financial policy documents instead of a chatbot guessing fees or limits. It retrieves supporting evidence first and gives sources, or says the information isn't available."

### 0:30–1:05 — Architecture
Show the README architecture diagram.
"The six PDFs go through extraction and cleaning, section-aware chunking, TF-IDF embeddings, and an in-memory sparse vector store. A query is embedded and compared using cosine similarity. The top five evidence chunks become the context for the LLM. The server verifies generated quote and citation IDs before rendering an answer. FastAPI exposes the API and the web interface."

### 1:05–1:40 — Preprocessing / chunking
Show ingest.py or the README preprocessing section.
"The documents contain 152 pages and many repeated FAQs. I remove the table of contents, normalize broken currency symbols and whitespace, preserve tables where possible, and keep sections intact. Longer sections are capped at roughly 260 words with up to 45 words of overlap. FAQ questions and answers stay together even across pages. I deduplicate equivalent FAQs, leaving 201 chunks and 60 distinct FAQ pairs, with page metadata."

### 1:40–2:15 — Embeddings / retrieval / model
"I selected word and character TF-IDF because the financial dataset has exact terms, abbreviations and numbers. The vectors are sparse, and the vector database is a small in-memory index. Cosine search combines word and character similarities plus FAQ question matching. I reserve up to two retrieval slots for policy sections so unseen questions have useful context. The local model is Qwen2.5:3b through Ollama, which avoids per-call API costs. A hosted Gemini adapter is provided for deployment. The LLM gets only retrieved evidence and generates a JSON selection of quotes; unsupported answers are refused."

### 2:15–2:55 — Evaluation and quality
Show evaluation dashboard; if you ran live LLM results, also open that JSON.
"I created 28 labelled questions: 22 answerable and six unsupported. Hit at five checks whether a retrieved chunk contains the reference facts; MRR measures the first relevant rank. Answer fact match checks keywords and expected source. The measured offline evaluation found evidence in the top five for 22 of 22, correctly answered all 18 FAQ cases, and declined all six unsupported cases. The four policy-only questions were not answered offline; that is why I enable the LLM. Citation metadata and verbatim quote tests passed for the 18 offline answers. Word-only Hit@5 was also 100%, so I can't claim a recall gain from the blended approach on this small set. The nine automated tests pass, including a mocked model response. [If tested, give actual live model results and mention any fallback.]"

### 2:55–4:10 — Live demonstration
- Open app. Confirm provider visible in header and response footer.
- Ask: "What is the foreclosure charge if I close my personal loan in 18 months?" Open the citation.
- Follow up: "What about after 26 months?"
- Ask: "What is the annual fee for the FinBase Metal credit card?" This is a policy-only question; demonstrate actual model evidence if it succeeds.
- Ask: "How do I bake a cake?" Show the abstention.
- Show `/docs` briefly.
If the model is slow, use one real answer plus one follow-up and one abstention. Do not mislabel fallback as LLM output.

### 4:10–4:45 — Challenges and improvements
"Duplicate FAQs and inconsistent section names were key challenges; I keep original page references and deduplicate repeated answers. Lexical retrieval can miss semantic paraphrases, and exact quotations reduce fabrication but don't prove full understanding. With more time I would add dense embeddings and reranking, independent human evaluation, better table extraction, production security, and monitoring. Thank you."

Finish before 5:00.
