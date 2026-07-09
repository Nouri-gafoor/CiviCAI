import os
import re
import time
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

        self.model_name = model_name or self._pick_working_model()
        print(f"✅ Using Gemini model: {self.model_name}")

        self.model = genai.GenerativeModel(
            self.model_name,
            generation_config={
                "temperature": 0.1,
                "max_output_tokens": 2048,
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

        flash = [name for name in supported if "flash" in name.lower()]
        if flash:
            return flash[0]

        return supported[0]

    def _detect_intent(self, question: str) -> str:
        q = (question or "").lower().strip()

        if any(k in q for k in [
            "request letter", "letter", "application letter",
            "draft letter", "write a letter", "write letter"
        ]):
            return "letter"

        if any(k in q for k in [
            "summary", "summarize", "summaries", "short summary",
            "give me summary", "give me the summary",
            "summary of this document", "summaries of this document",
            "explain this document", "explain the document"
        ]):
            return "summary"

        if any(k in q for k in [
            "next step", "next steps", "what next",
            "what should i do next", "procedure",
            "process", "how to apply"
        ]):
            return "next_steps"

        if any(k in q for k in [
            "fill", "filling", "how to fill",
            "help me fill", "what should i write"
        ]):
            return "form_help"

        if any(k in q for k in [
            "rules", "rule", "clause", "clauses",
            "conditions", "requirements", "eligibility",
            "list all", "steps", "procedure"
        ]):
            return "rule_query"
        
        if any(k in q for k in [
            "extract", "json", "details", "key details"
            ]):
            return "extract_json"
        
        return "qa"

    def _clean_output(self, text: str) -> str:
        text = (text or "").strip()
        text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
        text = re.sub(r"\*(.*?)\*", r"\1", text)
        text = text.replace("###", "")
        text = text.replace("---", "")
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()
    
    def translate_to_english(self, text):
        try:
            resp = self.model.generate_content(
                f"""
                Translate the following Malayalam text to clear English.
                Only return the translated sentence.
                
                Text:
                {text}
                """
                )
            return (resp.text or "").strip()
        except:
            return text
    
    def _fallback_answer_from_context(self, contexts, lang="en") -> str:
        if not contexts:
            return NOT_FOUND

        text = " ".join(contexts[:3]).strip()
        text = re.sub(r"\s+", " ", text)

        if not text:
            return NOT_FOUND

        sentences = re.split(r'(?<=[.!?])\s+', text)
        useful = []

        for s in sentences:
            s = s.strip()
            if len(s) < 20:
                continue
            if s not in useful:
                useful.append(s)
            if len(useful) == 3:
                break

        if not useful:
            useful = [text[:400]]

        if lang.startswith("ml"):
            return self._clean_output(
                "ജെമിനി ഇപ്പോൾ ലഭ്യമല്ല. ഡോക്യുമെന്റിൽ നിന്ന് കണ്ടെത്തിയ പ്രധാന വിവരങ്ങൾ:\n\n- "
                + "\n- ".join(useful)
            )

        return self._clean_output(
            "Gemini is temporarily unavailable. Key details found in the document:\n\n- "
            + "\n- ".join(useful)
        )

    def _expand_neighbors(self, hits):
        if not hits:
            return hits

        extra_hits = []
        seen_ids = set()

        for score, meta in hits:
            chunk_id = int(meta.get("chunk_id", -1))
            stored_name = meta.get("stored_name")

            seen_ids.add((stored_name, chunk_id))
            extra_hits.append((score, meta))

            for offset in [-1, 1]:
                neighbor_id = chunk_id + offset
                if neighbor_id < 0:
                    continue

                neighbor_results = self.store.search(
                    self.embed_fn(["document"])[0],
                    k=50,
                    filter_meta={"stored_name": stored_name}
                )

                for nscore, nmeta in neighbor_results:
                    nid = int(nmeta.get("chunk_id", -1))
                    key = (nmeta.get("stored_name"), nid)
                    if nid == neighbor_id and key not in seen_ids:
                        extra_hits.append((nscore, nmeta))
                        seen_ids.add(key)

        extra_hits.sort(key=lambda x: x[1].get("chunk_id", 0))
        return extra_hits

    def answer(self, question, top_k=10, active_doc=None, lang="en"):
        if self.store.count() == 0:
            return {"answer": "No documents uploaded yet.", "sources": []}

        question = (question or "").strip()
        if not question:
            return {"answer": "Please type a question.", "sources": []}

        lang = (lang or "en").strip().lower()
        intent = self._detect_intent(question)

        if lang.startswith("ml"):
            lang_instruction = (
                "IMPORTANT: You MUST answer ENTIRELY in Malayalam script only. "
                "Do NOT use any English words or sentences in your response. "
                "Always write numbers and amounts as numerals (1, 2, 100, 5000) not as Malayalam words. "
                "Keep the answer short and easy to understand. "
                "Do not use markdown symbols."
            )
        else:
            lang_instruction = (
                "Answer ONLY using the provided document content. "
                "Do NOT add external information or assumptions. "
                "If information is not present, say 'Not found in document'. "
            )

        if intent == "summary":
            search_query = "document summary main purpose important details"
            retrieve_k = 15
        elif intent == "letter":
            search_query = question
            retrieve_k = 5
        elif intent == "next_steps":
            search_query = "procedure next steps how to apply process"
            retrieve_k = 12
        elif intent == "form_help":
            search_query = question + " form fields name address id details to fill application"
            retrieve_k = 12
        elif intent == "rule_query":
            search_query = question + " rules clauses conditions requirements eligibility"
            retrieve_k = 15
        elif intent == "extract_json":
            search_query = "name date of birth address id number aadhaar details form information"
            retrieve_k = 15
        else:
            search_query = question
            retrieve_k = top_k



        # ✅ FIX: normalize search query for embeddings
        if lang.startswith("ml"):
            embed_query = self.translate_to_english(question)
        else:
            embed_query = search_query

        q_vec = self.embed_fn([embed_query])[0]

        hits = self.store.search(
            q_vec,
            k=retrieve_k,
            filter_meta={"stored_name": active_doc} if active_doc else None
        )

        print("\n===== RAG DEBUG =====")
        print("Intent:", intent)
        print("Lang:", lang)
        print("Question:", question)
        print("Search Q:", embed_query)
        print("FAISS count:", self.store.count())
        print("Hits:", len(hits))
        if hits:
            print("Top score:", hits[0][0])
            print("Top chunk preview:", hits[0][1].get("chunk_text", "")[:200])
        print("=====================\n")

        if not hits and intent in ["letter", "summary", "next_steps", "form_help", "rule_query", "extract_json"]:
            backup_vec = self.embed_fn(["document"])[0]
            hits = self.store.search(
                backup_vec,
                k=max(retrieve_k, 15),
                filter_meta={"stored_name": active_doc} if active_doc else None
            )

        if not hits:
            return {"answer": NOT_FOUND, "sources": []}

        if intent in ["qa", "rule_query"]:
            hits = self._expand_neighbors(hits[:5])

        contexts = []
        sources = []
        seen_texts = set()

        for score, meta in hits:
            text = (meta.get("chunk_text") or "").strip()
            if not text:
                continue

            normalized = re.sub(r"\s+", " ", text)
            if normalized in seen_texts:
                continue
            seen_texts.add(normalized)

            contexts.append(text)
            sources.append({
                "original_name": meta.get("original_name", ""),
                "stored_name": meta.get("stored_name", ""),
                "chunk_id": int(meta.get("chunk_id", -1)),
                "score": float(score),
            })

        if not contexts:
            return {"answer": NOT_FOUND, "sources": []}

        context_text = "\n\n".join(contexts[:10])[:16000]

        if intent == "summary":
            prompt = f"""
You are GovAssist AI.

TASK:
Summarize the uploaded document clearly and briefly.

RULES:
1) Use only the context below.
2) MUST include all of these if present:
   - Document type (certificate, form, order etc.)
   - Name of the person
   - Key dates (issue date, birth date, expiry etc.)
   - Certificate or document number
   - Issuing authority or office
   - Main purpose of the document
3) Keep it simple and human-readable.
4) {lang_instruction}

CONTEXT:
{context_text}
""".strip()


        elif intent == "letter":
            prompt = f"""
You are GovAssist AI.

TASK:
Write a formal application letter based on the user's request.

RULES:
1) You MAY use general knowledge of official letter formats.
2) You MAY use document context if useful.
3) If details are missing, use placeholders like:
   [Your Name], [Address], [Date]
4) Keep it formal and clear.
5) {lang_instruction}

USER REQUEST:
{question}

DOCUMENT CONTEXT (optional):
{context_text}
""".strip()
        
        elif intent == "rule_query":
            prompt = f"""
You are GovAssist AI.

RULES:
RULES:
1) Answer only using the context below.
2) If the answer is not clearly present, reply exactly:
Not found in the uploaded document.
3) Keep it simple.
4) Do not guess.
5) {lang_instruction}

QUESTION:
{question}

CONTEXT:
{context_text}
""".strip()

        elif intent == "extract_json":
            prompt = f"""
You are GovAssist AI.

TASK:
Extract important key details from the document and return ONLY in JSON format.

RULES:
1) Use only the context below.
2) Do NOT add explanation.
3) If value not found, use null.
4) Return valid JSON only.
5) JSON keys MUST be in English.

FORMAT:
{{
  "name": "",
  "date_of_birth": "",
  "address": "",
  "id_number": "",
  "other_details": ""
}}

CONTEXT:
{context_text}
""".strip()

        elif intent == "qa":
            prompt = f"""
You are GovAssist AI.

RULES:
1) Answer using the context below.
2) Keep it simple.
3) Do not guess.
4) {lang_instruction}

QUESTION:
{question}

CONTEXT:
{context_text}
""".strip()

        else:
            prompt = f"""
You are GovAssist AI.

TASK:
Respond to the user's request using only the context below.

RULES:
1) Use only facts present in the context.
2) If some details are missing, use placeholders.
3) Keep it simple and human-readable.
4) {lang_instruction}

USER REQUEST:
{question}

CONTEXT:
{context_text}
""".strip()

        try:
            resp = self.model.generate_content(prompt)
            answer = (resp.text or "").strip()

        except Exception as e:
            print("Gemini error:", e)
            err_text = str(e).lower()

            if "429" in err_text or "quota" in err_text or "rate limit" in err_text:
                try:
                    time.sleep(2)
                    resp = self.model.generate_content(prompt)
                    answer = (resp.text or "").strip()
                except Exception:
                    answer = self._fallback_answer_from_context(contexts, lang)
            else:
                answer = self._fallback_answer_from_context(contexts, lang)

        if not answer:
            answer = NOT_FOUND

        answer = self._clean_output(answer)
        
        # ✅ ADD THIS BLOCK HERE
        if lang.startswith("ml"):
            try:
                translated = self.model.generate_content(
                    f"Translate the following text ENTIRELY into Malayalam. "
                    f"Return ONLY the Malayalam translation. No English. No explanation.\n\n{answer}"
                )
                if translated.text:
                    answer = translated.text.strip()
            except:
                pass

        # ✅ FIX: detect broken Malayalam output
        if lang.startswith("ml"):
            if re.fullmatch(r"[ത\s]+", answer) or len(answer.strip()) < 3:
                answer = self._fallback_answer_from_context(contexts, lang)
        
        # ✅ normalize not found
        if "not found in the uploaded document" in answer.lower():
            answer = NOT_FOUND

        return {"answer": answer, "sources": sources}