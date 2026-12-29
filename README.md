# Drive-Safe Motor Insurance Policy Chatbot

A conversational RAG chatbot that answers customer questions about the **Drive-Safe Essential** and **Drive-Safe Comprehensive** motor insurance policy documents strictly from the provided PDFs, with multi-turn memory, Pydantic-validated structured JSON output, and deterministic verbatim quote verification.

---

## 1. Architecture & Working

```
Policy PDFs (Essential & Comprehensive)
        │
        ▼
  pdf_loader.py       ──► PyMuPDF text + table extraction & section-aware chunking
        │
        ▼
  retriever.py        ──► Hybrid BM25 + TF-IDF Cosine Similarity (Reciprocal Rank Fusion)
        │                 + policy-aware boosting & cross-policy representation
        ▼
  chatbot.py          ──► Contextual query rewriting (uses conversation memory)
        │                 + Grounded prompt + Pydantic structured JSON validation
        ▼
  llm_client.py       ──► REST client for Gemini, OpenAI, Groq, or Ollama (.env config)
        │
        ▼
  grounding.py        ──► Deterministic verbatim source_quote verification guard
        │
        ▼
  app.py / cli.py     ──► Streamlit UI ("View Policy Reference" expander) & CLI runner
```

### Project Files
- `app.py` — Streamlit chat interface with expandable **View Policy Reference**, sidebar PDF uploader, retrieval debug toggle, and Markdown/JSON conversation export.
- `cli.py` — Interactive CLI chat loop and `--batch` runner for executing the mandatory test conversation into submission logs.
- `src/config.py` — Loads configuration and API keys strictly from `.env` / environment variables (never hardcoded).
- `src/schemas.py` — Pydantic models (`PolicyChunk`, `RetrievalResult`, `RawLLMAnswer`, `PolicyAnswer`).
- `src/pdf_loader.py` — Extracts text and tables from PDFs with PyMuPDF, tracks section headings, and chunks with overlap.
- `src/retriever.py` — Pure-Python BM25Okapi + scikit-learn TF-IDF bigram cosine similarity fused via RRF.
- `src/llm_client.py` — Zero-extra-SDK `httpx` REST client supporting Gemini, OpenAI, Groq, and local Ollama.
- `src/grounding.py` — Post-generation anti-hallucination guard verifying every quoted segment verbatim against retrieved chunks.
- `src/chatbot.py` — Orchestrates memory, follow-up query rewriting, retrieval, LLM structured generation (with 1 repair retry), and grounding.
- `tests/test_pipeline.py` — Unit and integration tests (uses temporary synthetic PDFs and a mock LLM).
- `tests/mandatory_questions.json` — The 6 mandatory test turns + 1 unsupported-question test.

---

## 2. How Document Retrieval Is Implemented

1. **Extraction & Tables:** `PyMuPDF` extracts each page's text and detects tables via `page.find_tables()`. Tables (e.g., engine-capacity deductible slabs) are formatted as `col1 | col2` rows so numeric values stay attached to their labels.
2. **Structure-Aware Chunking:** Paragraphs are grouped up to `CHUNK_MAX_CHARS` (default `900`) with trailing paragraph overlap (`150` chars), preserving `policy_name`, `page_number`, and inferred `section` heading on every chunk.
3. **Unit-Aware Tokenization:** Expressions like `1600 cc` and `1600cc` are normalized to share the same token (`1600cc`), preventing mismatches on engine-capacity queries.
4. **Hybrid Scoring (BM25 + TF-IDF + RRF):**
   - BM25Okapi captures exact keyword and numeric matches (`2200cc`, `₹2,500`, `laptop`).
   - Bigram TF-IDF cosine similarity captures multi-word insurance phrases (`compulsory deductible`, `zero depreciation`).
   - Reciprocal Rank Fusion merges both rankings without fragile score-scaling weights.
5. **Policy-Aware Coverage:** When one plan is explicitly named (e.g., *Essential* or *Comprehensive*), its chunks get a soft boost (`1.18x`) while reserving 1 slot for the other policy so comparison questions (like adding Zero Depreciation to Essential) retrieve both plans.

---

## 3. How Conversational Memory Is Maintained

- The chatbot keeps the full turn history (`ChatMessage` list) for the active session.
- For follow-up turns (detected via short length or referential markers like `"it"`, `"that"`, `"what if"`, `"instead"`, `"in addition"`), the chatbot rewrites the latest message into a standalone search query using the recent history before running retrieval.
- Example: after asking about a `1600cc` car's compulsory deductible, `"And what if it were a 2200cc car?"` is rewritten to `"What will my compulsory deductible be for a 2200cc car?"` so retrieval targets the right deductible slab.
- If LLM query rewriting fails transiently, a deterministic fallback combines the current question with the previous two customer turns.

---

## 4. How Hallucinations & Unsupported Answers Are Handled

Four defense layers work together:
1. **Strict Grounding Prompt + `temperature=0.0`:** Instructs the LLM to answer strictly from retrieved excerpts, distinguish Essential vs. Comprehensive, treat explicit exclusions as supported `"No, ..."` answers with verbatim quotes, and return `is_supported: false` with `source_quote: ""` when information is missing.
2. **Native JSON Mode + Pydantic Schema:** Enforces the structured response format:
   ```json
   {
     "reply": "Your compulsory deductible is ₹2,000.",
     "source_quote": "Exact verbatim extract from the policy document.",
     "is_supported": true
   }
   ```
   Invalid JSON or schema mismatches trigger one automatic repair retry.
3. **Deterministic Verbatim Quote Verifier (`src/grounding.py`):** Every claimed `source_quote` (including multi-clause quotes joined by `...`) is normalized for cosmetic typography/whitespace and verified to exist **verbatim** inside the retrieved policy excerpts. If the model returns `is_supported: true` with an empty or fabricated quote, the verifier automatically downgrades `is_supported` to `false`, clears `source_quote`, and informs the user.
4. **Metadata Backfilling:** `page_number` and `section` shown in the UI are populated directly from the verified matched chunk rather than blindly trusting the LLM.

---

## 5. Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure an LLM Provider
Copy `.env.example` to `.env` and fill in **one** provider (never commit `.env`):
```env
GEMINI_API_KEY=your_key_here
# or OPENAI_API_KEY=your_key_here
# or GROQ_API_KEY=your_key_here
# or LLM_PROVIDER=ollama
```

### 3. Add the Policy PDFs
Place the two PDF documents in `policies/`:
- `policies/Drive-Safe Essential.pdf`
- `policies/Drive-Safe Comprehensive.pdf`

*(You can also upload them directly inside the Streamlit sidebar.)*

### 4. Run the Streamlit Web App
```bash
streamlit run app.py
```

### 5. Run the CLI or Mandatory Test Batch
```bash
# Interactive chat
python cli.py

# Run all mandatory test questions + unsupported test and save logs
python cli.py --batch tests/mandatory_questions.json --out logs/mandatory_test_log.md --json-out logs/mandatory_test_log.json --debug
```

### 6. Run Unit & Integration Tests
```bash
pytest -v
```

---

## 6. Development Failures & Fixes

1. **Retrieval miss on `"Does the Comprehensive plan cover my laptop?"`:** During testing, the query initially ranked the *Optional Add-ons* chunk above the *Personal Belongings / Laptops Exclusion* chunk. Root cause: (1) exact tokenization missed the singular/plural pair `"laptop"` vs. `"laptops"`, and (2) indexing `policy_name` inside the searchable text inflated scores on short chunks containing `"Comprehensive plan"`.
   - **Fix:** Added lightweight plural normalization (`_stem_token`) in `src/retriever.py`, moved policy-name matching out of lexical TF-IDF/BM25 text into dedicated metadata boosting (`detect_target_policies()`), and added unit-joined tokenization (`1600 cc` ↔ `1600cc`) plus cross-policy slot reservation so comparison queries retrieve both plans.
2. **Inaccurate section heading metadata on verified quotes:** On the live Drive-Safe PDFs, Turn 5 (laptop exclusion) was initially attributed to `SECTION 3: OPTIONAL ADD-ONS` because PyMuPDF merged the heading transition into the same overlapping chunk.
   - **Fix:** Updated `src/pdf_loader.py` to split paragraphs cleanly before `SECTION N:` headings, and added `_find_section_for_quote()` in `src/grounding.py` to attach the exact nearest preceding section heading for each verified quote.
3. **Deprecated Gemini model ID:** Google AI Studio returned `404` for `gemini-2.5-flash` for new keys and recommended `gemini-3.5-flash-lite`. Updated the default model in `src/config.py`, `.env.example`, and `.env`.

## 7. Live Mandatory Test Results

Verified end-to-end against `Drive-Safe-Essential-Policy.pdf` and `Drive-Safe-Comprehensive-Policy.pdf` using `gemini-3.5-flash-lite` (13 chunks total):
- Full Markdown log: [`logs/mandatory_test_log.md`](logs/mandatory_test_log.md)
- Structured JSON log: [`logs/mandatory_test_log.json`](logs/mandatory_test_log.json)

| Turn | Question Summary | Result | Policy / Page / Section | Verified |
|---|---|---|---|---|
| 1 | 1600cc compulsory deductible | ₹2,000 per claim | Both / p1 / SECTION 2: DEDUCTIBLES & DISCOUNTS | `true` |
| 2 | 2200cc follow-up | ₹2,000 per claim (above 1500cc; no hallucinated slab) | Both / p1 / SECTION 2: DEDUCTIBLES & DISCOUNTS | `true` |
| 3 | Reduce annual premium? | Voluntary deductible (₹2,500) → 10% OD discount | Both / p1 / SECTION 2: DEDUCTIBLES & DISCOUNTS | `true` |
| 4 | ₹2,500 voluntary + 2200cc compulsory | Yes, additional ₹2,500 on top of ₹2,000 | Both / p1 / SECTION 2: DEDUCTIBLES & DISCOUNTS | `true` |
| 5 | Laptop stolen in Comprehensive | No — personal electronics/laptops excluded | Comprehensive / p2 / SECTION 4: GENERAL EXCLUSIONS (NOT COVERED) | `true` |
| 6 | Zero Dep on Essential instead? | No — exclusive to Comprehensive | Essential / p1 / SECTION 3: OPTIONAL ADD-ONS ELIGIBILITY | `true` |
| 7 | No Claim Bonus (NCB) after 3 yrs *(unsupported)* | Unavailable in provided policy documents | None (`source_quote: ""`, `is_supported: false`) | N/A |

### Streamlit UI Screenshots

![Drive-Safe App Home](screenshots/01_app_home.png)
![Compulsory Deductible & 2200cc Follow-Up](screenshots/02_deductibles_followup.png)
![Laptop Exclusion & Zero Depreciation on Essential](screenshots/03_exclusions_and_addons.png)

### Full Conversation Transcript (with Policy References & JSON Output)

#### Turn 1
**Customer:** Hi, I have a 1600cc car. What will my compulsory deductible be?  
**Assistant:** For a private car with an engine capacity above 1500cc, your compulsory deductible is ₹2,000 per claim.  
**View Policy Reference** (`Both | Page 1 | SECTION 2: DEDUCTIBLES & DISCOUNTS` — Quote Verified: `true`):
> "Compulsory Deductible | Private cars with engine capacity above 1500cc | ₹2,000 per claim | Mandatory (No discount)"

```json
{
  "reply": "For a private car with an engine capacity above 1500cc, your compulsory deductible is ₹2,000 per claim.",
  "source_quote": "Compulsory Deductible | Private cars with engine capacity above 1500cc | ₹2,000 per claim | Mandatory (No discount)",
  "is_supported": true
}
```

#### Turn 2
**Customer:** And what if it were a 2200cc car?  
**Resolved Search Query:** `What is the compulsory deductible for a private car with an engine capacity of 2200cc?`  
**Assistant:** For a private car with an engine capacity of 2200cc (which is above 1500cc), your compulsory deductible is ₹2,000 per claim.  
**View Policy Reference** (`Both | Page 1 | SECTION 2: DEDUCTIBLES & DISCOUNTS` — Quote Verified: `true`):
> "Compulsory Deductible | Private cars with engine capacity above 1500cc | ₹2,000 per claim | Mandatory (No discount)"

```json
{
  "reply": "For a private car with an engine capacity of 2200cc (which is above 1500cc), your compulsory deductible is ₹2,000 per claim.",
  "source_quote": "Compulsory Deductible | Private cars with engine capacity above 1500cc | ₹2,000 per claim | Mandatory (No discount)",
  "is_supported": true
}
```

#### Turn 3
**Customer:** Is there an option to reduce my annual premium?  
**Assistant:** Yes, you can choose a voluntary deductible at policy inception, which is an additional ₹2,500 per claim and provides a 10% discount on your annual own-damage premium.  
**View Policy Reference** (`Both | Page 1 | SECTION 2: DEDUCTIBLES & DISCOUNTS` — Quote Verified: `true`):
> "Voluntary Deductible | Optional policyholder election at policy inception | Additional ₹2,500 per claim | 10% discount on annual own-damage premium"

```json
{
  "reply": "Yes, you can choose a voluntary deductible at policy inception, which is an additional ₹2,500 per claim and provides a 10% discount on your annual own-damage premium.",
  "source_quote": "Voluntary Deductible | Optional policyholder election at policy inception | Additional ₹2,500 per claim | 10% discount on annual own-damage premium",
  "is_supported": true
}
```

#### Turn 4
**Customer:** If I choose the ₹2,500 voluntary deductible, would that be in addition to the compulsory deductible for my 2200cc car?  
**Resolved Search Query:** `compulsory deductible and voluntary deductible interaction 2200cc car ₹2,500`  
**Assistant:** Yes, if you choose the voluntary deductible, it is an additional ₹2,500 per claim on top of your compulsory deductible of ₹2,000 per claim for your 2200cc car. *(In the Streamlit UI run, the assistant also summed this explicitly as a combined total of ₹4,500 per claim.)*  
**View Policy Reference** (`Both | Page 1 | SECTION 2: DEDUCTIBLES & DISCOUNTS` — Quote Verified: `true`):
> "Compulsory Deductible | Private cars with engine capacity above 1500cc | ₹2,000 per claim | Mandatory (No discount) ... Voluntary Deductible | Optional policyholder election at policy inception | Additional ₹2,500 per claim | 10% discount on annual own-damage premium"

```json
{
  "reply": "Yes, if you choose the voluntary deductible, it is an additional ₹2,500 per claim on top of your compulsory deductible of ₹2,000 per claim for your 2200cc car.",
  "source_quote": "Compulsory Deductible | Private cars with engine capacity above 1500cc | ₹2,000 per claim | Mandatory (No discount) ... Voluntary Deductible | Optional policyholder election at policy inception | Additional ₹2,500 per claim | 10% discount on annual own-damage premium",
  "is_supported": true
}
```

#### Turn 5
**Customer:** Does the Comprehensive plan cover my laptop if someone breaks the window and steals it?  
**Resolved Search Query:** `Comprehensive plan laptop theft broken window coverage`  
**Assistant:** No, the Comprehensive plan does not cover laptops. The policy explicitly excludes the loss or theft of personal electronics, laptops, luggage, or valuables kept inside the vehicle.  
**View Policy Reference** (`Drive-Safe Comprehensive | Page 2 | SECTION 4: GENERAL EXCLUSIONS (NOT COVERED)` — Quote Verified: `true`):
> "Personal Belongings: Loss or theft of personal electronics, laptops, luggage, or valuables kept inside the vehicle."

```json
{
  "reply": "No, the Comprehensive plan does not cover laptops. The policy explicitly excludes the loss or theft of personal electronics, laptops, luggage, or valuables kept inside the vehicle.",
  "source_quote": "Personal Belongings: Loss or theft of personal electronics, laptops, luggage, or valuables kept inside the vehicle.",
  "is_supported": true
}
```

#### Turn 6
**Customer:** Can I add Zero Depreciation to the Essential plan instead?  
**Resolved Search Query:** `Zero Depreciation cover Essential plan addition eligibility`  
**Assistant:** No, you cannot add Zero Depreciation to the Essential plan. Optional add-on covers (including Zero Depreciation Cover, Engine Protect, and Roadside Assistance) are NOT available with Drive-Safe Essential. Customers seeking add-on protection must upgrade to Drive-Safe Comprehensive.  
**View Policy Reference** (`Drive-Safe Essential | Page 1 | SECTION 3: OPTIONAL ADD-ONS ELIGIBILITY` — Quote Verified: `true`):
> "Optional add-on covers (including Zero Depreciation Cover, Engine Protect, and Roadside Assistance) are NOT available with Drive-Safe Essential. Customers seeking add-on protection must upgrade to Drive-Safe Comprehensive."

```json
{
  "reply": "No, you cannot add Zero Depreciation to the Essential plan. Optional add-on covers (including Zero Depreciation Cover, Engine Protect, and Roadside Assistance) are NOT available with Drive-Safe Essential. Customers seeking add-on protection must upgrade to Drive-Safe Comprehensive.",
  "source_quote": "Optional add-on covers (including Zero Depreciation Cover, Engine Protect, and Roadside Assistance) are NOT available with Drive-Safe Essential. Customers seeking add-on protection must upgrade to Drive-Safe Comprehensive.",
  "is_supported": true
}
```

#### Turn 7 *(Unsupported-Question Test)*
**Customer:** Does Drive-Safe offer a No Claim Bonus (NCB) discount after 3 claim-free years?  
**Assistant:** This information is not available in the provided policy documents.  
**View Policy Reference:** *(none — unsupported / unavailable in policy documents)*

```json
{
  "reply": "This information is not available in the provided policy documents.",
  "source_quote": "",
  "is_supported": false
}
```
