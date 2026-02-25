import os
import google.generativeai as genai

NOT_FOUND = "Not found in the uploaded document."

class GeminiRAGPipeline:
    def __init__(self, store, processed_dir, embed_fn, model_name=None):
        self.store = store
        self.processed_dir = processed_dir
        self.embed_fn = embed_fn

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set.")

        genai.configure(api_key=api_key)

        # Auto pick a working model if not provided
        self.model_name = model_name or self._pick_working_model()
        print(f"✅ Using Gemini model: {self.model_name}")

        self.model = genai.GenerativeModel(
            self.model_name,
            generation_config={
                "temperature": 0.2,        # small creativity for drafts
                "max_output_tokens": 700,  # better for letters/summary
            },
        )

    def _pick_working_model(self) -> str:
        models = list(genai.list_models())
        supported = []
        for m in models:
            methods = getattr(m, "supported_generation_methods", []) or []
            if "generateContent" in methods:
                supported.append(m.name)

        if not supported:
            raise RuntimeError("No Gemini models support generateContent for this API key.")

        # Prefer flash models
        flash = [name for name in supported if "flash" in name.lower()]
        if flash:
            return flash[0]

        return supported[0]

    # ---------------- INTENT ROUTER ----------------
    def _detect_intent(self, question: str) -> str:
        q = (question or "").lower().strip()

        # letter/draft
        if any(k in q for k in ["request letter", "letter", "application letter", "draft letter", "write a letter", "write letter"]):
            return "letter"

        # summary
        if any(k in q for k in ["summary", "summarize", "short summary", "explain this document", "explain the document"]):
            return "summary"

        # next steps
        if any(k in q for k in ["next step", "next steps", "what next", "what should i do next", "procedure", "process", "how to apply"]):
            return "next_steps"

        # form filling help
        if any(k in q for k in ["fill", "filling", "how to fill", "help me fill", "what should i write"]):
            return "form_help"

        # default factual Q/A
        return "qa"

    # ---------------- MAIN ANSWER ----------------
    def answer(self, question, top_k=10, active_doc=None):
        if self.store.count() == 0:
            return {"answer": "No documents uploaded yet.", "sources": []}

        question = (question or "").strip()
        if not question:
            return {"answer": "Please type a question.", "sources": []}

        # 1) embed question
        q_vec = self.embed_fn([question])[0]

        # 2) retrieve (only active doc if provided)
        hits = self.store.search(
            q_vec,
            k=top_k,
            filter_meta={"stored_name": active_doc} if active_doc else None
        )

        # Debug
        print("\n===== RAG DEBUG =====")
        print("Intent:", self._detect_intent(question))
        print("Q:", question)
        print("FAISS count:", self.store.count())
        print("Hits:", len(hits))
        if hits:
            print("Top score:", hits[0][0])
            print("Top chunk preview:", (hits[0][1].get("chunk_text", "")[:200]))
        print("=====================\n")

        contexts, sources = [], []
        for score, meta in hits:
            text = (meta.get("chunk_text") or "").strip()
            if not text:
                continue
            contexts.append(text)
            sources.append({
                "original_name": meta.get("original_name", ""),
                "stored_name": meta.get("stored_name", ""),
                "chunk_id": int(meta.get("chunk_id", -1)),
                "score": float(score),
            })

        if not contexts:
            return {"answer": NOT_FOUND, "sources": []}

        context_text = "\n\n---\n\n".join(contexts[:5])[:12000]

        intent = self._detect_intent(question)

        # 3) build prompt based on intent
        if intent == "qa":
            prompt = f"""
You are GovAssist AI (Government Document Assistant).

STRICT RULES:
1) Answer ONLY using the CONTEXT below.
2) If the answer is NOT clearly present in the CONTEXT, reply EXACTLY:
{NOT_FOUND}
3) Keep answer short and clear (1-3 lines).
4) Do NOT guess.

QUESTION:
{question}

CONTEXT:
{context_text}
""".strip()

        else:
            # ✅ Draft mode: allow generating output using doc facts + placeholders
            prompt = f"""
You are GovAssist AI (Government Document Assistant).

TASK:
Create the best response for the user request (letter/summary/next steps/form help) using the CONTEXT.

RULES:
1) You ARE ALLOWED to generate a draft/template (even if it is not written in the document).
2) Use ONLY facts present in CONTEXT (names, numbers, dates, addresses, IDs).
3) If some details are missing, use placeholders like [Mobile Number], [Email], [Office Address], [Date].
4) Do NOT invent new personal data.
5) Keep the output clear and well formatted.

USER REQUEST:
{question}

CONTEXT:
{context_text}
""".strip()

        # 4) call Gemini
        try:
            resp = self.model.generate_content(prompt)
            answer = (resp.text or "").strip()
        except Exception as e:
            print("Gemini error:", e)
            return {"answer": f"⚠️ Gemini error: {e}", "sources": sources}

        if not answer:
            answer = NOT_FOUND

        # only force NOT_FOUND in strict QA mode
        if intent == "qa" and "not found" in answer.lower():
            answer = NOT_FOUND

        return {"answer": answer, "sources": sources}