# CBC Editorial Assistant Chatbot — Router-based RAG Demo

A RAG chatbot that combines three specialized query engines behind a router to provide comprehensive editorial support for CBC content creators.

## Quick Start

### Prerequisites
- **Python 3.10+** (tested with 3.10)
- Valid API tokens (see Configuration below)

### Installation

1. **Create and activate virtual environment**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate 
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

### Configuration
Create a `.env` file in the project root:
```bash
# Choose ONE of the following:
HF_TOKEN="your_huggingface_token"        # For Hugging Face models
OR_TOKEN="your_openrouter_token"         # For OpenRouter models (recommended)
```

### Running the Application
```bash
streamlit run main.py
```

The app will automatically:
- Load pre-built FAISS indices from `storage/`
- Initialize the three specialized query engines
- Launch the interactive web interface at `http://localhost:8501`

**Troubleshooting**: If you encounter issues, delete the `storage/` folder to force index rebuilding.

---

## System Architecture

### Core Concept: Router-Based RAG
This system implements a **router-based architecture** that intelligently routes user queries to one of three specialized engines:

```
User Query → LLM Router → [Policy Engine | Headline Engine | Summarizer Engine] → Response
```

**Why This Architecture?**
- **Specialization**: Each engine is optimized for specific tasks rather than trying to handle everything
- **Accuracy**: Domain-specific prompts and logic improve response quality
- **Scalability**: Easy to add new specialized engines without affecting existing ones
- **Performance**: Targeted processing reduces computational overhead

### The Three Engines

#### 1. **Policy Q&A Engine** (`CitationQueryEngine`)
- **Purpose**: Answers questions about CBC editorial policies and guidelines
- **Data Source**: CBC Journalistic Standards and Practices (scraped via `scraper.py`)
- **Features**: 
  - Provides source citations for all answers
  - Uses semantic search across policy documents
  - Refines answers using multiple retrieved chunks

#### 2. **Headline Engine** (`HeadlineEngine`)
- **Purpose**: Generates SEO-optimized headlines for specific CBC articles
- **Data Source**: CBC news dataset (`news-dataset.json`)
- **Features**:
  - Exact article ID lookup (not similarity search)
  - SEO optimization with ≤65 character limit
  - Custom extraction logic for multi-article documents

#### 3. **Summarizer Engine** (`SummariserEngine`)
- **Purpose**: Creates tweet-length summaries (≤280 characters) of articles
- **Data Source**: CBC news dataset or raw text input
- **Features**:
  - Works with article IDs or plain text
  - Optimized for social media sharing
  - Includes relevant hashtags when space allows

### Technical Stack Rationale

#### **LlamaIndex Framework**
**Why chosen**: LlamaIndex provides a cohesive, end-to-end RAG pipeline that seamlessly integrates:
- Document ingestion and preprocessing
- Vector embedding and indexing
- Query processing and response generation
- Multiple LLM and vector store backends

**Alternative considered**: LangChain was considered but LlamaIndex's more focused RAG-specific API and better FAISS integration made it the superior choice for this use case.

#### **FAISS Vector Store** (`IndexHNSWFlat`)
**Why chosen**: 
- **Performance**: Hierarchical Navigable Small World (HNSW) algorithm provides sub-millisecond approximate nearest neighbor search
- **Memory Efficiency**: More memory-efficient than flat indices while maintaining high recall
- **Scalability**: Handles datasets from thousands to millions of vectors
- **Local**: No external dependencies, works offline

**Configuration**: `efSearch=200` for high recall, `M=32` for optimal speed/accuracy balance

#### **Embedding Model** (`BAAI/bge-large-en-v1.5`)
**Why chosen**:
- **Domain Performance**: Excellent performance on general English text
- **Dimension**: 1024 dimensions provide good semantic representation
- **Multilingual**: Handles CBC's English/French content mix
- **Open Source**: No API costs, consistent availability

#### **Text Chunking** (`SentenceSplitter`)
**Why chosen**:
- **Semantic Preservation**: Splits at sentence boundaries to maintain meaning
- **Optimal Size**: 512-token chunks with 64-token overlap balance context and precision
- **Minimal Overhead**: Computationally efficient compared to more complex chunking strategies

---

## Data Pipeline

### CBC Guidelines Extraction (`scraper.py`)

The scraper handles the complex task of extracting CBC's editorial guidelines from their dynamic web interface:

#### **Technical Challenges Solved**:
1. **JavaScript Rendering**: Uses `requests-html` with `pyppeteer` to render dynamic content
2. **Network Reliability**: Implements timeout handling and graceful error recovery
3. **Rate Limiting**: Built-in delays prevent overwhelming CBC's servers
4. **Data Structure**: Converts hierarchical web content to flat JSON for LlamaIndex consumption

#### **Scraping Process**:
```python
# Key steps in scraper.py:
1. Fetch main CBC guidelines page → Parse section titles
2. For each section → Navigate to dedicated page
3. Render JavaScript → Extract accordion/panel content  
4. Structure data → Save as JSONL then convert to JSON
```

#### **Why Custom Scraping?**
- **Data Freshness**: Always pulls latest CBC guidelines
- **Structure Preservation**: Maintains hierarchical organization of policies
- **Completeness**: Captures all sections including dynamically loaded content
- **Format Control**: Outputs in LlamaIndex-compatible JSON format

#### **Data Output**:
- `guidelines.jsonl`: One JSON object per line (streaming-friendly)
- `guidelines.json`: Complete array format (used by application)

---

## Key Features Demonstrated

### 1. **Intelligent Query Routing**
The system uses an LLM-based selector to route queries:
```python
# Example routing logic:
"What's CBC's policy on..." → Policy Engine
"Suggest headline for article: 1.234" → Headline Engine  
"Summarize article: 1.234" → Summarizer Engine
```

### 2. **Exact Article Retrieval**
**Problem Solved**: Vector similarity search was returning wrong articles for ID-based queries.

**Solution Implemented**: Custom extraction logic that:
- Searches documents for exact `"content_id": "{id}"` matches
- Extracts specific article JSON from multi-article documents
- Handles both single articles and article arrays

### 3. **Response Standardization**
All engines return proper `Response` objects compatible with LlamaIndex's event system, ensuring:
- Consistent error handling
- Proper event logging and monitoring
- Uniform response formatting

---

## Usage Examples

### Policy Questions
```
Q: "What is CBC's policy on protecting children's privacy on social media?"
A: CBC takes care to protect the privacy of children using social media, especially those aged 15 and under, who may lack the judgment to consent to interviews and the publication of their information [1, 3]. They avoid providing information that could identify children to protect them from online predators and follow standards for children's participation applicable to all platforms when contacting them through social media [1, 3]. CBC also recognizes that children and youth have freedom of expression and the right to information, and their realities cannot be fully reflected without them being heard in reporting [3]. While parents or guardians' judgment is generally respected, CBC will carefully assess the impacts of publication according to the specifics of each situation, respecting the will and interests of the child or youth [3]. Provincial laws may also include restrictions on publishing information about children in state care or involved with the justice system [3]. CBC acknowledges that children (15 and younger) and youth (16 or 17) may not have the experience to weigh the consequences of publishing their statements, but they still have freedom of expression and the right to information, and their perspectives are crucial for accurate reporting [9]. 

```

### SEO Headline Generation
```
Q: "Suggest an SEO-optimized headline for this article: 1.5434542"
A: "Watch World Cup Bobsleigh & Skeleton from Germany"
```

### Social Media Summaries
```
Q: "Summarize this article for a Twitter post: 1.5434542"
A: "Watch the World Cup bobsleigh and skeleton races live from Germany! 🇩🇪 #Bobsleigh"
```

---

## Development Notes

### Performance Optimizations
- **Caching**: Streamlit's `@st.cache_resource` prevents rebuilding indices on every run
- **Lazy Loading**: Models and indices load only when needed
- **Efficient Search**: FAISS HNSW provides O(log n) search complexity

### Error Handling
- **Graceful Fallbacks**: If exact article ID not found, provides helpful error messages
- **Robust Parsing**: Multiple parsing strategies for handling malformed data
- **Network Resilience**: Timeout and retry logic in scraper


---

## Project Structure
```
chatbot/
├── main.py              # Main Streamlit application & engine implementations
├── scraper.py           # CBC guidelines extraction utility
├── requirements.txt     # Python dependencies
├── news-dataset.json    # CBC articles dataset (provided)
├── guidelines.json      # Scraped CBC editorial policies
├── storage/             # FAISS indices and LlamaIndex storage
├── .env                 # API tokens (create this)
└── DEMO.mp4             # Demo
```

---

## Demo
Watch the system in action: [Demo Video](DEMO.mp4)