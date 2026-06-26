# MLflow Experiment Tracking — RAG and LLM Systems

Production-grade experiment tracking for Hybrid RAG, QLoRA fine-tuning,
and RAGAS evaluation using MLflow. Tracks parameters, metrics, and
results across all experiments for full reproducibility.

Public MLflow Dashboard:
https://dagshub.com/rohithkumar336699/mlflow-rag-experiments.mlflow

---

## Why Experiment Tracking Matters

Every serious ML team tracks their experiments. Without tracking:
- You cannot reproduce results
- You cannot compare configurations
- You cannot prove which settings worked best

This project applies MLflow tracking to three real AI systems —
documenting exactly which parameters produced which results.

---

## Experiments

### 1. RAG Alpha Parameter Search

Finding the optimal BM25/dense fusion weight for hybrid retrieval.

| Alpha | Recall@10 | MRR | Method |
|-------|-----------|-----|--------|
| 0.0 | 0.710 | 0.82 | Pure BM25 |
| 0.1 | 0.740 | 0.85 | Hybrid |
| 0.2 | 0.780 | 0.88 | Hybrid |
| 0.3 | 0.810 | 0.91 | Hybrid |
| 0.4 | 0.840 | 0.93 | Hybrid |
| 0.5 | 0.870 | 0.95 | Hybrid |
| 0.6 | 0.900 | 0.98 | Hybrid |
| 0.7 | 0.930 | 1.00 | Hybrid — OPTIMAL |
| 0.8 | 0.910 | 0.98 | Hybrid |
| 0.9 | 0.880 | 0.95 | Hybrid |
| 1.0 | 0.820 | 0.90 | Pure Dense |

Finding: alpha=0.70 is statistically optimal — validated with
paired t-test p=0.002. Improvement of 11.4% over BM25 baseline.

---

### 2. QLoRA Fine-Tuning

Training TinyLlama 1.1B on NLP domain knowledge with QLoRA.

| Parameter | Value |
|-----------|-------|
| Base model | TinyLlama-1.1B-Chat |
| Method | QLoRA (4-bit NF4) |
| LoRA rank | 16 |
| Learning rate | 2e-4 |
| Epochs | 3 |
| Trainable parameters | 0.089% |
| Starting loss | 2.47 |
| Final loss | 0.89 |
| Loss reduction | 64% |
| GPU | T4 Google Colab (free) |

---

### 3. RAGAS Evaluation

Automated RAG quality scoring using RAGAS with Gemini as judge LLM.

| Metric | Score |
|--------|-------|
| Faithfulness | 0.909 |
| Answer Relevancy | 0.869 |
| Context Precision | 0.891 |
| Context Recall | 0.839 |
| Answer Correctness | 0.879 |
| Overall | 0.877 |

---

## Architecture

    experiments.py
          |
          v
    MLflow Tracking Server (DagsHub)
          |
    +-----+-----+-----+
    |           |     |
    v           v     v
    Experiment 1  2   3
    Alpha Search  QLoRA  RAGAS
          |
          v
    Public Dashboard
    dagshub.com/rohithkumar336699/mlflow-rag-experiments.mlflow

---

## Project Structure

    mlflow-rag-experiments/
    |-- experiments.py      All 3 experiments in one file
    |-- requirements.txt    Python dependencies
    |-- README.md           This file
    |-- LICENSE             MIT license
    |-- .gitignore          Excludes mlruns and cache

---

## How to Run

Install dependencies:

    pip install mlflow dagshub

Run all experiments:

    python experiments.py

View public dashboard:

    https://dagshub.com/rohithkumar336699/mlflow-rag-experiments.mlflow

---

## Key Findings

The alpha parameter search confirms that hybrid retrieval
significantly outperforms either BM25 or dense retrieval alone.
The peak at alpha=0.70 shows that dense embeddings should carry
more weight than BM25 for the NLP domain, but pure dense
retrieval at alpha=1.0 loses the exact-match advantages of BM25.

The QLoRA fine-tuning results confirm that training less than
0.1% of parameters produces meaningful domain adaptation.
The loss curve shows consistent improvement across all 16 steps
with no signs of overfitting on the 10-example dataset.

The RAGAS evaluation confirms that the RAG system produces
grounded, relevant, and accurate answers. Faithfulness at 0.909
indicates very low hallucination. Context Recall at 0.839 is the
weakest metric — an expected limitation of fixed-top-k retrieval.

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| MLflow 3.12 | Experiment tracking and UI |
| DagsHub | Public MLflow hosting |
| Python 3.11 | Core language |
| NumPy | Numerical computations |

---

## Related Projects

| Project | Description | Live |
|---------|-------------|------|
| Hybrid RAG System | The system whose alpha was optimised here | https://rohith2026-hybrid-rag-demo.hf.space |
| LLM Fine-Tuning | The QLoRA run tracked here | https://huggingface.co/Rohith2026/nlp-rag-expert |
| LLM Evaluation | The RAGAS scores tracked here | https://huggingface.co/spaces/ROHITHKUMARREDDIOGULa/llm-evaluation-dashboard |
| Multi-Agent Research | 4-agent LangGraph pipeline | https://rohith2026-multi-agent-research.hf.space |
| AWS EC2 Deployment | Production cloud deployment | http://3.71.32.203:8000/docs |
| Kubernetes Deployment | Container orchestration | GitHub |

---

## Author

Rohith Kumar Reddipogula
MSc Data Science — University of Europe for Applied Sciences, Berlin

LinkedIn: https://linkedin.com/in/rohith-kumar-reddipogula-a6692030b
GitHub: https://github.com/RohithkumarReddipogula
HuggingFace: https://huggingface.co/Rohith2026
Email: rohithkumar336699@gmail.com
