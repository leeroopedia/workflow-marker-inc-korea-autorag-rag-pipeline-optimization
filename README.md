# AutoRAG: RAG Pipeline Optimization

> Automatically find the best RAG pipeline configuration by exhaustively evaluating module combinations against your evaluation dataset.

## Overview

### What is this?

This workflow automates the process of finding the optimal Retrieval-Augmented Generation (RAG) pipeline for your data. Instead of manually testing different retrieval strategies, rerankers, prompt templates, and language models, it systematically evaluates all specified combinations and tells you which setup works best.

### Why use this?

Building a RAG system involves many interconnected choices: which retrieval method to use (BM25, vector search, hybrid), how to rank results, what prompt template to apply, and which LLM to generate answers with. Each choice affects downstream performance, and the best combination depends heavily on your specific dataset. Without this workflow, you would need to manually test each configuration, track metrics in spreadsheets, and compare results by hand -- a process that is tedious and error-prone.

### When to use this?

Use this workflow when you have:
- A QA evaluation dataset (questions with ground-truth answers and relevant document IDs)
- A corpus of documents to retrieve from
- Multiple retrieval/generation strategies you want to compare

**Example use cases:**
- Selecting between BM25, vector search, and hybrid retrieval for a domain-specific knowledge base
- Tuning prompt templates for better answer quality on your evaluation set
- Comparing LLM models (GPT-4o-mini vs GPT-4o) on cost/quality tradeoffs
- Finding the best reranking and filtering configuration for your retrieval pipeline

---

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI API key (for default configurations)
- QA and corpus parquet files (see [Data Format](#data-format) below)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-marker-inc-korea-autorag-rag-pipeline-optimization.git
cd workflow-marker-inc-korea-autorag-rag-pipeline-optimization
pip install -r requirements.txt
```

### Basic Usage

```bash
# Set your OpenAI API key
export OPENAI_API_KEY="sk-..."

# Run with the simple OpenAI configuration
python scripts/run_optimization.py \
    --config config/simple_openai.yaml \
    --qa_data_path data/qa.parquet \
    --corpus_data_path data/corpus.parquet \
    --project_dir ./project_dir
```

Or use AutoRAG's native CLI directly:

```bash
autorag evaluate \
    --config config/simple_openai.yaml \
    --qa_data_path data/qa.parquet \
    --corpus_data_path data/corpus.parquet \
    --project_dir ./project_dir
```

---

## Project Structure

```
workflow-marker-inc-korea-autorag-rag-pipeline-optimization/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── simple_openai.yaml              # Minimal config to get started
│   └── experiments/
│       ├── compact_retrieval.yaml      # Retrieval-focused evaluation
│       └── full_pipeline.yaml          # All node types evaluated
├── src/
│   ├── __init__.py
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── evaluator.py               # Trial orchestration
│   │   ├── strategy.py                # Module selection strategies
│   │   ├── validator.py               # Pre-trial config validation
│   │   └── dashboard.py               # Results visualization
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── bm25.py                    # BM25 index building
│   │   └── vectordb.py                # Vector database embedding
│   ├── nodes/
│   │   ├── __init__.py
│   │   ├── node_line.py               # Sequential node execution
│   │   └── registry.py                # Module/node plugin registry
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── node.py                    # Node configuration schema
│   │   └── module.py                  # Module configuration schema
│   └── utils/
│       ├── __init__.py
│       ├── config.py                  # YAML config loading
│       └── param_utils.py             # Parameter combination expansion
├── scripts/
│   ├── run_optimization.py            # Main entry point
│   ├── validate_config.py             # Config validation
│   ├── view_dashboard.py              # Interactive results dashboard
│   └── run_with_autorag.py            # Native AutoRAG wrapper
└── tests/
    ├── __init__.py
    ├── test_config.py
    ├── test_strategy.py
    └── test_schemas.py
```

**Why this structure?** The repository mirrors the evaluation/benchmarking workflow pattern: `config/` defines the search space, `src/evaluation/` handles trial orchestration and selection, `src/ingestion/` manages retrieval index construction, `src/nodes/` handles the pipeline execution DAG, and `scripts/` provides clear entry points for each workflow step.

---

## Configuration

The YAML configuration file defines the full search space for pipeline optimization. It specifies which modules to evaluate at each pipeline stage and their parameter grids.

### Configuration Hierarchy

```
YAML Config
├── vectordb (optional)          # Vector database connection settings
└── node_lines[]                 # Sequential pipeline stages
    └── nodes[]                  # Processing steps within a stage
        ├── node_type            # e.g., "lexical_retrieval", "generator"
        ├── strategy             # How to pick the best module
        │   ├── metrics[]        # Metrics to optimize
        │   └── speed_threshold  # Optional latency cutoff (seconds)
        └── modules[]            # Candidate implementations
            ├── module_type      # e.g., "bm25", "vectordb", "llama_index_llm"
            └── param: [val1, val2]  # Parameter grid (list = try all)
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `node_lines[].node_line_name` | Name for a sequential group of nodes | Required |
| `nodes[].node_type` | Type of pipeline node | Required |
| `nodes[].strategy.metrics` | Metrics for best-module selection | Required |
| `nodes[].strategy.speed_threshold` | Max seconds per query (optional) | None |
| `modules[].module_type` | Module implementation identifier | Required |
| `top_k` | Number of documents to retrieve | 10 |

### Available Node Types

| Node Type | Pipeline Stage | Example Modules |
|-----------|---------------|-----------------|
| `query_expansion` | Pre-retrieval | `pass_query_expansion`, `query_decompose` |
| `lexical_retrieval` | Retrieval | `bm25` |
| `semantic_retrieval` | Retrieval | `vectordb` |
| `hybrid_retrieval` | Retrieval | `hybrid_rrf`, `hybrid_cc` |
| `passage_reranker` | Post-retrieval | `monot5`, `cohere_reranker` |
| `passage_filter` | Post-retrieval | `similarity_threshold_cutoff`, `percentile_cutoff` |
| `passage_augmenter` | Post-retrieval | `prev_next_augmenter` |
| `prompt_maker` | Generation | `fstring`, `long_context_reorder` |
| `generator` | Generation | `llama_index_llm` |

### Selection Strategies

| Strategy | Description |
|----------|-------------|
| `mean` | Average metric scores across all queries (default) |
| `reciprocal_rank` | Sum of reciprocal ranks across metrics |
| `normalized_mean` | Min-max normalize each metric, then average |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare your data

You need two parquet files:

**QA dataset** (`qa.parquet`):
| Column | Type | Description |
|--------|------|-------------|
| `qid` | str | Unique question ID |
| `query` | str | The question text |
| `retrieval_gt` | list[list[str]] | Ground-truth document IDs |
| `generation_gt` | list[str] | Ground-truth answer texts |

**Corpus dataset** (`corpus.parquet`):
| Column | Type | Description |
|--------|------|-------------|
| `doc_id` | str | Unique document ID |
| `contents` | str | Document text |
| `metadata` | dict | Optional metadata |

#### 2. Validate your configuration

```bash
python scripts/validate_config.py \
    --config config/simple_openai.yaml \
    --qa_data_path data/qa.parquet \
    --corpus_data_path data/corpus.parquet
```

This runs a mini-trial with 5 sampled QA rows to catch config errors early.

#### 3. Run the optimization

```bash
python scripts/run_optimization.py \
    --config config/experiments/compact_retrieval.yaml \
    --qa_data_path data/qa.parquet \
    --corpus_data_path data/corpus.parquet \
    --project_dir ./project_dir
```

#### 4. Review results

```bash
python scripts/view_dashboard.py --trial_dir project_dir/0
```

This launches an interactive dashboard at `http://localhost:7690`.

#### 5. Extract the best pipeline

After optimization, the trial directory contains a `summary.csv` with the best module per node and their performance metrics.

### Advanced Options

```bash
# Skip validation for faster iteration
python scripts/run_optimization.py --config config.yaml \
    --qa_data_path qa.parquet --corpus_data_path corpus.parquet \
    --skip_validation

# Skip data ingestion (reuse existing indexes)
python scripts/run_optimization.py --config config.yaml \
    --qa_data_path qa.parquet --corpus_data_path corpus.parquet \
    --skip_ingest

# Use a different dashboard port
python scripts/view_dashboard.py --trial_dir project_dir/0 --port 8080
```

### Data Format

The QA and corpus data can be generated using AutoRAG's [Evaluation Data Creation](https://marker-inc-korea.github.io/AutoRAG/) workflow, or created manually following the parquet schema described above.

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses standard Python conventions with type hints on all function signatures. Modules include docstrings with Args/Returns documentation.

---

## References

- [AutoRAG GitHub Repository](https://github.com/Marker-Inc-Korea/AutoRAG)
- [AutoRAG Documentation](https://marker-inc-korea.github.io/AutoRAG/)
- [AutoRAG Paper (arXiv:2410.20878)](https://arxiv.org/abs/2410.20878)

---

## License

This project follows the license of the original [AutoRAG](https://github.com/Marker-Inc-Korea/AutoRAG) repository.
