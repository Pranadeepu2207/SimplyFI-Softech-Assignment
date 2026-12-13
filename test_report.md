# Test Report: College FAQ RAG Chatbot

## Test Environment
- **Dataset:** `data/college_faq.csv` (24 records)
- **Embedding Model:** `all-MiniLM-L6-v2` (384 dimensions, L2-normalized)
- **Vector Store:** FAISS `IndexFlatIP` (`data/faiss_index/`)
- **Retrieval Config:** `top_k = 3`, `similarity_threshold = 0.40`
- **LLM Model:** Groq `openai/gpt-oss-20b`
- **Fallback Response:** `"I could not find this information in the provided dataset."`

---

## Test Cases

| Test Case | Question Type | User Question | Top Retrieved Record (Score) | Expected Result | Actual Result | Grounded | Status |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Factual | What courses are available? | Record #1 (0.748) | Correct course information (B.Tech, MBA, MCA) | "The college offers undergraduate and postgraduate programs including B.Tech (Computer Science, Electronics, Mechanical, Civil), MBA, and MCA." | Yes | Pass |
| 2 | Factual | What is the admission process? | Record #2 (0.753) | Entrance exam, online application, counseling, verification | "Students must qualify through the national or state-level entrance examination, submit the online application form, and participate in counseling and document verification." | Yes | Pass |
| 3 | Factual | Does the college provide hostel facilities? | Record #11 (0.804) | Separate hostel facilities for boys and girls | "Yes, the college provides separate on-campus hostel facilities for boys and girls with furnished rooms, 24/7 security, Wi-Fi, and a dining mess." | Yes | Pass |
| 4 | Paraphrased | Which programs can students study? | Record #1 (0.449) | Relevant course information (B.Tech, MBA, MCA) | Lists undergraduate B.Tech (CSE, Electronics, Mechanical, Civil) and postgraduate MBA and MCA programs. | Yes | Pass |
| 5 | Factual | What is the placement support? | Record #13 (0.701) | Training and Placement Cell support details | "The college has a dedicated Training and Placement Cell that provides resume workshops, mock interviews, aptitude training, internship coordination, and campus recruitment drives." | Yes | Pass |
| 6 | Out-of-Dataset | What is the weather today? | None (threshold gated) | Fallback response | "I could not find this information in the provided dataset." | Yes | Pass |
| 7 | Out-of-Dataset | What scholarships are available? | None (threshold gated) | Fallback response | "I could not find this information in the provided dataset." | Yes | Pass |
| 8 | Paraphrased | Explain the admission procedure. | Record #2 (0.695) | Admission process information | Summarizes entrance exam, online application, required documents, counseling, document verification, and March/August schedule from Records #2, #7, and #6. | Yes | Pass |
| 9 | Out-of-Dataset (Borderline) | What is the hostel fee? | Record #12 (0.439) | Fallback response (hostel fee not in dataset) | "I could not find this information in the provided dataset." (Layer 2 LLM grounding rejected because retrieved context only describes hostel amenities, not fees). | Yes | Pass |
| 10 | Factual | What facilities does the college offer? | Record #16 (0.741) | Library, labs, auditorium, sports complex, cafeteria, Wi-Fi | "The campus features a central library, modern computer and engineering labs, smart classrooms, an auditorium, a sports complex, a cafeteria, a medical center, and campus-wide Wi-Fi." | Yes | Pass |

---

## Summary
- **Total Test Cases Run:** 10
- **Passed:** 10 / 10
- **Failed:** 0
- **Grounding & Hallucination Prevention:** Both Layer 1 (similarity threshold `0.40`) and Layer 2 (strict grounding prompt) successfully prevented hallucination across all out-of-dataset and borderline queries.
