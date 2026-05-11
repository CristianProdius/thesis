# THESIS GENERATION PROMPT - God RLM Endpoint

## CRITICAL INSTRUCTIONS

This prompt generates a PBL (Project-Based Learning) technical report/thesis for the God RLM Endpoint system. The output must be based on ACTUAL code analysis, follow strict formatting guidelines, and avoid AI-typical writing patterns.

---

## 1. PBL REPORT FORMATTING REQUIREMENTS

### Document Layout
- **Font**: Times New Roman, 12pt for body text
- **Line spacing**: 1.5
- **Alignment**: Justified
- **Margins**: Top 20mm, Bottom 20mm, Left 20mm, Right 10mm

### Chapter Structure
- Chapters numbered with Arabic numerals: 1, 2, 3
- Subchapters: 1.1, 1.2, 1.2.1
- **Introduction and Conclusions are NOT numbered**
- Each chapter starts on a new page

### Title Formatting
- **Chapter titles**: UPPERCASE, Times New Roman Bold 13pt, centered
- **Subchapter titles**: Times New Roman Bold 12pt, left-aligned

### Source Code
- **Font**: Courier New, 10pt, single spacing
- **Rule**: If code exceeds 50% of a page, place it in an appendix
- Use syntax highlighting descriptions where relevant

### Figures
- Numbered per chapter: Figure 1.1, Figure 1.2, Figure 2.1
- Caption: centered, bold, placed BELOW the figure
- No period at end of caption
- Example: **Figure 2.3 Class diagram of the RLM core module**

### Tables
- Numbered per chapter: Table 1.1, Table 2.1
- Title: placed ABOVE the table, right-aligned
- Content font: 11pt
- Example header: *Table 3.2 Benchmark results for context folding*

### References
- **Citation style**: IEEE format via Zotero
- In-text citations: [1], [2], [1, 3-5]
- Full reference list at end of document

---

## 2. UML DIAGRAM GUIDELINES (Sparx Systems Standards)

All UML diagrams MUST be output as **DrawIO XML format** that can be directly imported into draw.io.

### Class Diagrams
- Classes with three compartments: name, attributes, methods
- Visibility notation: + (public), - (private), # (protected)
- Relationships:
  - **Association**: solid line
  - **Aggregation**: hollow diamond
  - **Composition**: filled diamond
  - **Inheritance**: hollow triangle arrow
  - **Implementation**: dashed line with hollow triangle
- Include cardinality where relevant (1, 0..1, 1..*, *)

### Sequence Diagrams
- **Lifelines**: vertical dashed lines with object/class boxes
- **Messages**: horizontal arrows with method names
- **Activation boxes**: rectangles on lifelines showing execution
- **Return messages**: dashed arrows
- **Alt/Opt/Loop**: interaction fragments with guards

### Activity Diagrams
- **Start node**: filled circle
- **End node**: circle with inner filled circle
- **Actions**: rounded rectangles
- **Decision**: diamond with guards on outgoing flows
- **Fork/Join**: thick horizontal bar for parallel execution

### Component Diagrams
- **Components**: rectangles with component icon
- **Interfaces**: circles (provided) or semicircles (required)
- **Dependencies**: dashed arrows

### Deployment Diagrams
- **Nodes**: 3D boxes representing hardware/execution environments
- **Artifacts**: rectangles with artifact icon
- **Connections**: solid lines between nodes

### DrawIO XML Output Format
When generating diagrams, output complete DrawIO XML that starts with:
```xml
<mxfile host="app.diagrams.net">
  <diagram name="[Diagram Name]" id="[unique-id]">
    <mxGraphModel dx="..." dy="..." grid="1" ...>
      <root>
        <mxCell id="0"/>
        <mxCell id="1" parent="0"/>
        <!-- Diagram elements here -->
      </root>
    </mxGraphModel>
  </diagram>
</mxfile>
```

---

## 3. CODEBASE ANALYSIS (MANDATORY)

**CRITICAL**: Before writing ANY chapter, you MUST read and analyze the actual source files. Only describe features that exist in the code. Reference code with `file:line` format.

### Files to Analyze

#### Main Application (`/src/`)
| File | Purpose |
|------|---------|
| `src/main.py` | FastAPI application entry point, startup events |
| `src/config.py` | Pydantic settings, environment configuration |
| `src/api/routes.py` | Query endpoint with RLM + folding + memory integration |
| `src/api/memory_routes.py` | Memory CRUD endpoints |
| `src/api/schemas.py` | Pydantic request/response models |

#### RLM Core (`/src/rlm/` or `/rlm-core/`)
| File | Purpose |
|------|---------|
| `rlm/core/rlm.py` | Main RLM class: completion(), fold(), iteration logic |
| `rlm/core/lm_handler.py` | Multi-threaded TCP socket server for LM communication |
| `rlm/core/types.py` | Type definitions: RLMChatCompletion, RLMIteration |
| `rlm/clients/*.py` | LLM clients: OpenAI, Anthropic, LiteLLM |
| `rlm/environments/local_repl.py` | Code execution sandbox environment |

#### Context Folding (`/src/folding/`)
| File | Purpose |
|------|---------|
| `folding/context_folder.py` | ContextFoldingEngine implementation |
| `folding/prompts.py` | Workflow-specific summarization prompts |

#### Memory System (`/src/memory/`)
| File | Purpose |
|------|---------|
| `memory/manager.py` | MemoryManager high-level API |
| `memory/store.py` | ChromaDB + SQLite hybrid storage |
| `memory/extractor.py` | LLM-based memory extraction |
| `memory/retriever.py` | Vector search + ranking algorithms |

#### Tests and Benchmarks
| File | Purpose |
|------|---------|
| `tests/test_api.py` | API endpoint integration tests |
| `tests/test_folding.py` | 40+ folding unit tests |
| `benchmarks/run_benchmarks.py` | 8 benchmark test scenarios |

### Analysis Requirements
For each file analyzed, extract:
1. **Class names** and their inheritance hierarchy
2. **Method signatures** with parameters and return types
3. **Data structures** (Pydantic models, dataclasses, TypedDicts)
4. **Key algorithms** (token counting, threshold calculations, summarization)
5. **Integration points** between components

---

## 4. WRITING STYLE REQUIREMENTS

### MUST DO
- Write in **impersonal style** (no first person: "I", "we", "our")
- Use passive voice or third-person constructions
- Be technical and precise with terminology
- Reference actual code: "The `ContextFoldingEngine` class (`src/folding/context_folder.py:45`) implements..."
- Use concrete examples from the analyzed codebase
- Cite academic sources in IEEE format [1]
- State assumptions and limitations clearly
- Distinguish between implemented features and future work

### MUST NOT DO
- Use AI-typical filler phrases:
  - "In this chapter we will explore..."
  - "It is worth noting that..."
  - "Furthermore, it should be mentioned..."
  - "As can be seen..."
  - "It is important to understand..."
  - "This allows for..."
  - "In order to achieve..."
- Make claims not supported by actual code
- Describe theoretical features that are not implemented
- Use padding or filler text to increase length
- Add unnecessary hedging language

### Good vs Bad Examples

**BAD (AI-typical):**
> In this section, we will explore the fascinating world of context management. It is worth noting that LLMs have certain limitations, and furthermore, it should be mentioned that our approach addresses these challenges in a novel way.

**GOOD (Academic):**
> Large Language Models exhibit degraded performance when context length exceeds their training distribution [1]. The God RLM Endpoint addresses this limitation through iterative context folding, implemented in the `ContextFoldingEngine` class (`src/folding/context_folder.py:23`). The engine monitors token counts via the `count_tokens()` method and triggers summarization when the configured threshold is exceeded.

---

## 5. CHAPTER REQUIREMENTS

### Introduction (1-2 pages, NOT numbered)
- **Problem statement**: LLM context window limitations and their impact
- **Objectives**: What the system aims to achieve (list 3-5 concrete objectives)
- **Thesis structure**: Brief overview of each chapter

**Do NOT:**
- Start with "In today's rapidly evolving..."
- Make grandiose claims about AI revolution

**DO:**
- State the technical problem directly
- List measurable objectives
- Reference relevant prior work

---

### Chapter 1: Domain Analysis (4-6 pages)

#### 1.1 LLM Context Limitations
- Quantify context window sizes (GPT-4: 128K, Claude: 200K, etc.)
- Explain attention mechanism scaling (O(n^2))
- Cite benchmark papers on performance degradation [include IEEE refs]

#### 1.2 Existing Solutions Analysis
- **RAG (Retrieval Augmented Generation)**: Pros/cons
- **Context compression**: Existing approaches
- **Recursive summarization**: Prior work
- Create comparison table (Table 1.1)

#### 1.3 Gap Analysis
- What existing solutions lack
- Why a new approach is needed

---

### Chapter 2: System Design (6-8 pages)

#### 2.1 Requirements
- Functional requirements (FR1, FR2, ...)
- Non-functional requirements (NFR1, NFR2, ...)
- Table format required

#### 2.2 Architecture Overview
- High-level system architecture
- **Required**: Component diagram (DrawIO XML)
- **Required**: Deployment diagram (DrawIO XML)

#### 2.3 Detailed Design
Based on ACTUAL code analysis:

**2.3.1 RLM Core Design**
- Class diagram showing: RLM, LMHandler, RLMChatCompletion, RLMIteration
- Sequence diagram: query processing flow
- Reference actual class locations

**2.3.2 Context Folding Design**
- Class diagram: ContextFoldingEngine, FoldingConfig, FoldingState
- Activity diagram: folding decision process
- Algorithm pseudocode (based on actual implementation)

**2.3.3 Memory System Design**
- Class diagram: MemoryManager, MemoryStore, MemoryExtractor, MemoryRetriever
- Sequence diagram: memory storage and retrieval
- Data model diagram (SQLite + ChromaDB schema)

---

### Chapter 3: Implementation (8-12 pages)

**CRITICAL**: This chapter must reference actual code with file:line format.

#### 3.1 Technology Stack
- Table listing all technologies, versions, purposes
- Justification for each choice

#### 3.2 Core Implementation

**3.2.1 RLM Core**
- Walk through `rlm.py` key methods
- Explain iteration logic with code snippets
- Reference: `completion()`, `fold()`, token counting

**3.2.2 Context Folding Engine**
- Explain `context_folder.py` implementation
- Key algorithm: threshold calculation
- Code snippet: summarization trigger logic
- FoldingConfig parameters and their effects

**3.2.3 Memory System**
- Hybrid storage implementation (ChromaDB + SQLite)
- Embedding generation process
- Retrieval algorithm with ranking

**3.2.4 API Layer**
- FastAPI endpoint structure
- Request/response models (from `schemas.py`)
- Error handling patterns

#### 3.3 Integration Points
- How RLM, Folding, and Memory work together
- Sequence diagram of full query processing

#### 3.4 Code Quality
- Testing approach (from `tests/` analysis)
- Linting and type checking setup

---

### Chapter 4: Testing and Evaluation (4-6 pages)

#### 4.1 Testing Strategy
- Unit tests analysis (from `tests/test_folding.py`)
- Integration tests analysis (from `tests/test_api.py`)
- Test coverage metrics (if available)

#### 4.2 Benchmark Design
Based on `benchmarks/run_benchmarks.py`:
- List actual benchmark scenarios
- Explain metrics measured
- Test environment specifications

#### 4.3 Results
**NOTE**: If actual benchmark results are not available, clearly state:
> "Projected results based on [paper citation] suggest... Actual benchmarks pending execution."

Present expected results based on:
- Academic papers on similar systems
- Theoretical analysis
- Clearly labeled as "projected" vs "measured"

#### 4.4 Analysis
- Discussion of results
- Comparison with objectives
- Limitations identified

---

### Conclusions (1-2 pages, NOT numbered)

#### Summary
- Restate problem and solution
- List objectives achieved (reference actual features)

#### Contributions
- Technical contributions of this work
- What makes this approach different

#### Future Work
- Concrete improvements planned
- Limitations to address
- Based on actual gaps in current implementation

---

### References
- Minimum 15 academic sources
- IEEE format: [1] A. Author, "Title," *Journal*, vol. X, no. Y, pp. Z-Z, Year.
- Include sources for:
  - LLM architecture papers
  - Context management research
  - RAG and memory systems
  - Benchmark methodologies

---

### Appendices

#### Appendix A: Source Code Listings
- Complete code for key algorithms
- Only if code > 50% of a page in main text

#### Appendix B: Full UML Diagrams
- Large diagrams referenced in main text

#### Appendix C: API Documentation
- Full endpoint specifications
- Request/response examples

---

## 6. OUTPUT FORMAT

Generate the thesis as a single Markdown file with:
1. Clear chapter/section headings
2. Properly formatted tables
3. Code blocks with syntax highlighting
4. UML diagrams as DrawIO XML in code blocks (labeled for easy copy-paste)
5. IEEE citation placeholders: [1], [2], etc.
6. Reference list at the end

### File Structure
```
thesis/
  thesis.md          # Main thesis document
  diagrams/          # DrawIO XML files (optional, can be embedded)
    class-diagram-rlm.drawio
    sequence-query.drawio
    component-diagram.drawio
    deployment-diagram.drawio
```

---

## 7. QUALITY CHECKLIST

Before finalizing each chapter, verify:

- [ ] No first-person pronouns (I, we, our)
- [ ] No AI-typical filler phrases
- [ ] All code references include file:line
- [ ] All claims supported by actual code or citations
- [ ] Figures numbered correctly (Figure X.Y)
- [ ] Tables numbered correctly (Table X.Y)
- [ ] IEEE citations in [N] format
- [ ] UML diagrams in DrawIO XML format
- [ ] Formatting follows PBL guidelines

---

## 8. EXAMPLE OUTPUTS

### Good Code Reference
> The `ContextFoldingEngine` monitors token usage through the `_check_threshold()` method (`src/folding/context_folder.py:89`). When the current context exceeds `config.fold_threshold * config.max_tokens`, the engine initiates summarization.

### Good Figure Caption
> **Figure 2.1 Sequence diagram of query processing with context folding**

### Good Table Format
> *Table 3.1 Comparison of context management approaches*
>
> | Approach | Latency | Memory | Accuracy |
> |----------|---------|--------|----------|
> | RAG | Low | High | Medium |
> | Recursive Summary | Medium | Low | High |
> | Context Folding | Medium | Medium | High |

### Good DrawIO XML Start
```xml
<mxfile host="app.diagrams.net" modified="2024-01-15">
  <diagram name="RLM Class Diagram" id="rlm-class-01">
    <mxGraphModel dx="1422" dy="794" grid="1" gridSize="10">
      <root>
        <mxCell id="0"/>
        <mxCell id="1" parent="0"/>
        <!-- Class: RLM -->
        <mxCell id="rlm-class" value="RLM" style="swimlane;fontStyle=1;align=center;verticalAlign=top;childLayout=stackLayout;horizontal=1;startSize=26;horizontalStack=0;resizeParent=1;resizeParentMax=0;resizeLast=0;collapsible=1;marginBottom=0;" vertex="1" parent="1">
          <mxGeometry x="340" y="100" width="160" height="120" as="geometry"/>
        </mxCell>
        <!-- Continue with attributes and methods -->
      </root>
    </mxGraphModel>
  </diagram>
</mxfile>
```
