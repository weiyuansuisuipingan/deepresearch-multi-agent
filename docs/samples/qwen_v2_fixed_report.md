## Overview
Retrieval-Augmented Generation (RAG) reduces hallucinations in Large Language Models (LLMs) by shifting reliance from internal parametric knowledge to external evidence mediation. This architectural reconfiguration aims to ground LLM outputs in retrieved documents, thereby constraining responses to factual content derived from a knowledge base rather than unverified model parameters [E1][E2].

## Core Mechanisms
RAG mitigates hallucinations through a two-stage process: (1) retrieval of relevant documents from an external knowledge base using a retriever, and (2) generation of answers conditioned on the retrieved context. By anchoring responses in externally sourced information, RAG reduces reliance on potentially inaccurate or fabricated internal knowledge [E1][E2]. The core idea is that if the LLM generates based on a reliable document, the likelihood of hallucination decreases—provided the retrieved content is accurate and relevant.

However, the effectiveness of this mechanism hinges on several factors:
- **Query Quality**: Vague or ambiguous queries can lead to retrieval of irrelevant or low-quality documents, undermining RAG's ability to mitigate hallucinations [E2].
- **Retriever Performance**: Retrieval noise and low-relevance documents, especially in large-scale corpora, degrade RAG performance and contribute to hallucinations [E1].

## Empirical Evidence & Limitations
Empirical support for RAG’s role in reducing hallucinations is limited but suggestive. Two key studies provide indirect validation:
- [E2] demonstrates that optimizing query generation via a query-document alignment score and LLM-based refinement improves retrieval precision and yields a 1.6% average accuracy gain, implying reduced hallucination risk due to better input grounding.
- [E1] introduces *Blended RAG*, combining dense vector (semantic) search with sparse encoding and hybrid query strategies. This approach outperforms fine-tuning on SQUAD and achieves superior results on IR benchmarks like NQ and TREC-COVID, suggesting enhanced robustness against hallucinations through improved retrieval fidelity.

Despite these advances, critical limitations exist:
- No controlled experimental studies directly benchmark RAG’s impact on hallucination rates using standardized datasets such as TruthfulQA, FactScore, MedQA, or HotpotQA.
- There are no established metrics for quantifying specific types of hallucinations (e.g., fabrication, contradiction) in RAG systems.
- Comparisons with fine-tuned or prompt-engineered baselines remain absent in the available evidence.

Thus, while RAG represents a significant epistemic shift toward evidence-mediated generation, its ability to suppress hallucinations remains conditional on retrieval quality and input design—highlighting persistent but reducible risks across domains and query types.

## References
- [E1] Blended RAG: Improving RAG Accuracy with Semantic Search and Hybrid Query-Based Retrievers (arXiv:2404.07220v2)
- [E2] Optimizing Query Generation for Enhanced Document Retrieval in RAG (arXiv:2407.12325v1)