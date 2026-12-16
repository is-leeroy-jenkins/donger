###### Donger

![](https://github.com/is-leeroy-jenkins/quazar/blob/main/resources/images/dongr-project.png)

<p align="center">
  <a href="#core-capabilities">Core Capabilities</a>
  &bull;
  <a href="#model-integration">Model Integration</a>
  &bull;
  <a href="#-configuration">Configuration</a>
  &bull;
  <a href="resources/installation.md">Installation</a>
  &bull;
  <a href="#application-features">Features</a>
  &bull;
  <a href="#data-storage--architecture">Architecture</a>
  &bull;
  <a href="#-core-runtime-requirements">Runtime</a>
  &bull;
  <a href="#-license">License</a>
</p>

___

[![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-0078FC?style=for-the-badge&logo=github)](https://is-leeroy-jenkins.github.io/quazar/)

## PyPI application

```powershell
python -m pip install quazar-py
quazar
```


See [installation](resources/installation.md) and
[PyPI publishing](resources/pypi-release.md).

The quazar is a xAI Grok-powered, multimodal application written in Python for data, financial
and policy analysis. It combines conversational ai and structured text
generation, image and audio workflows, document-grounded question answering,
file analysis and Collection management, prompt engineering, and SQLite-based data administration in one
analyst-oriented interface. Food is not included.



## 🎥 Demo

![](https://github.com/is-leeroy-jenkins/quazar/blob/main/resources/images/donger-demo.gif)

___

![](https://github.com/is-leeroy-jenkins/quazar/blob/main/resources/Donger-demo.gif)



## ☁️ Cloud

<table>
<tr>
<td align="center">
<img width="190" height="1" alt=""><br>
<a href="https://donger-py.streamlit.app/">
<img src="https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit App">
</a>
</td>

<td align="center">
<img width="190" height="1" alt=""><br>
<a href="https://dbc-a0c21f80-7bb3.cloud.databricks.com/browse/folders/2765817742527711?o=7474645703081351">
<img src="https://img.shields.io/badge/Databricks%20Repo-Donger-FF3621?logo=databricks&logoColor=white" alt="Databricks Notebook">
</a>
</td>

<td align="center">
<a href="https://leeroy.usw-16.palantirfoundry.com/shares/links/g3ofgagurigh2">
<img width="190" height="1" alt=""><br>
<img src="https://img.shields.io/badge/Palantir-Repo-101113?logo=palantir&logoColor=white" alt="Palantir Repo">
</a>
</td>
</tr>
</table>

## Core Capabilities

| Mode | Description |
| --- | --- |
| 💬 **Chat** | Lightweight conversational interaction with Grok and session-scoped message history |
| 📝 **Text** | Configurable text generation with model, inference, grounding, tool, response-format, and system-instruction controls |
| 🖼 **Images** | Image generation, editing, variation, and multimodal image analysis workflows exposed by the Grok wrapper |
| 🔊 **Audio** | Text-to-speech, transcription, translation, and audio-analysis workflows exposed by the Grok wrapper |
| 📚 **Document Q&A** | Upload, extract, chunk, and query supported documents with source-aware answers |
| 🧬 **Embeddings** | Generate, inspect, download, and persist text embeddings for semantic retrieval |
| 📁 **Files** | Upload, list, inspect, download, and delete xAI-managed files |
| 🗂️ **Collections** | Create and manage xAI Collections, attach documents, search grounded content, and converse against selected Collections |
| 🧩 **Prompt Engineering** | Create, search, edit, version, convert, and delete reusable prompt records |
| 🏛️ **Data Management** | Import, profile, filter, visualize, export, index, alter, and query local SQLite data |

## Architechture
![](https://github.com/is-leeroy-jenkins/quazar/blob/main/resources/images/donger-architecture.png)

___



## Model Integration

### xAI Grok

quazar routes provider-backed functionality through the local `grok` class. The interface
discovers wrapper capabilities at runtime and exposes only modes backed by an available Grok
class. The configured model families include Grok reasoning/text models and Grok image-generation
and image-editing models.

Depending on the selected model, quazar supports:

* Multi-turn chat and text generation.
* Configurable temperature, top-p, penalties, token limits, stop sequences, storage, streaming,
  and reasoning controls.
* Web search and xAI Collections search for grounded responses.
* Plain text, JSON object, and JSON Schema response formats.
* Image generation, image editing, and multimodal analysis.
* Audio generation and speech-processing workflows.
* File lifecycle and Collection document management.

### Domain Knowledge Collections

quazar is configured to work with xAI Collections covering federal financial regulations, public
laws, explanatory statements, governance material, DoD data and regulations, Army field manuals,
Army techniques publications, and Army style guides. Collection identifiers remain configuration
data and should be replaced with identifiers available to the deployed xAI account.

### Hugging Face Datasets

[![HuggingFace](https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-sm.svg)](https://huggingface.co/leeroy-jankins/datasets)

The project references curated datasets covering federal budget execution, appropriations and
fiscal law, accounting and audit standards, and DoD policy documentation. These repositories are
knowledge sources for retrieval and evaluation; this application does not load a Hugging Face
fine-tuned model directly in the current source.

## 🔑 Configuration

Obtain xAI credentials using the project’s [Grok API setup instructions](https://docs.x.ai/overview),
then configure the environment as described in the [environment setup guide](https://github.com/is-leeroy-jenkins/quazar/blob/main/docs/getting-started.md)) 

| Variable                  | Required                 | Purpose                                                                     |
|---------------------------|--------------------------|-----------------------------------------------------------------------------|
| `XAI_API_KEY`             | Yes                      | Grok inference, generation, embeddings, and standard file operations        |
| `XAI_MANAGEMENT_KEY`      | For management workflows | xAI Collection and management-plane operations when required by the wrapper |
| `XAI_MANAGEMENT_BASE_URL` | Optional                 | Overrides the configured xAI management endpoint                            |
| `LOG_DIR`                 | Optional                 | Overrides the local exception-log directory                                 |
| `LOG_PATH`                | Optional                 | Overrides the SQLite exception-log path                                     |
| `LOG_FILE`                | Optional                 | Overrides the exception-log table or logical file name                      |

The standard xAI API base URL is configured as `https://api.x.ai/v1`. API keys may also be entered
at runtime through the Streamlit sidebar. Treat credentials as secrets and do not commit them to
source control.

## 📦 Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

For Command Prompt, activate the environment with `.venv\Scripts\activate.bat`. On Linux or macOS,
use `source .venv/bin/activate`.

The repository must also contain the project-local `grok` and `boogr` package imported by
`app.py`, together with the configured `resources/`, `stores/`, and `logging/` directories.

## Application Features

### 1. Chat and Text Generation

* Chat mode provides a focused Grok conversation with retained session messages.
* Text mode provides detailed model, inference, grounding, response, and instruction controls.
* Prompt templates can be filtered by category and loaded into the active instruction editor.
* Responses can include extracted text, sources, structured content, and downloadable artifacts.

### 2. Grounding and Source Attribution

* Web search can be constrained by allowed domains.
* Collections search grounds responses in selected xAI knowledge collections.
* Response parsing extracts source titles, URLs, snippets, file citations, and Collection metadata
  when returned by the provider.
* Source-aware output supports review and auditability; it does not replace source validation.

### 3. Images and Audio

* Image workflows support provider-advertised generation, editing, variation, and analysis options.
* Uploaded images can be supplied to multimodal Grok models with configurable detail levels.
* Audio workflows support provider-advertised speech synthesis, transcription, translation, and
  analysis operations.
* Generated or transformed media can be previewed and downloaded from the application.

### 4. Document Q&A

* Accepts PDF, text, Markdown, Word, JSON, CSV, and Excel documents.
* Extracts text, applies configurable cleaning, and segments content by sentences with a token-window
  fallback.
* Builds local semantic context with sentence-transformer embeddings and similarity ranking.
* Sends selected context and the user’s question to Grok for a grounded answer.
* Maintains separate instructions, document state, messages, answers, and source output.

### 5. Embeddings

* Accepts direct text, uploaded content, processed text, or chunked input.
* Generates embeddings through the Grok embeddings wrapper when available.
* Displays vector dimensions, record counts, previews, and output tables.
* Supports CSV export and local SQLite persistence for downstream semantic search.

### 6. Files and Collections

* Files mode manages xAI-hosted assets through upload, list, retrieve, content, download, and delete
  operations exposed by the wrapper.
* Collections mode creates, lists, selects, updates, and deletes Collections.
* Documents can be uploaded and attached to a Collection, listed, inspected, and removed.
* Selected Collections can ground an interactive conversation through Collections Search.

### 7. Prompt Engineering

* Stores prompt name, category, content, version, variables, description, and timestamps in SQLite.
* Provides search, sorting, pagination, record selection, and an authoritative editor.
* Supports create, update, delete, clear, load, and XML/Markdown instruction conversion workflows.

### 8. Data Management

* Uses a local SQLite database at `stores/sqlite/Data.db` by default.
* Imports structured data, profiles tables, filters rows, aggregates values, and renders Plotly
  visualizations.
* Exports query and table results and supports index, table, column, and schema administration.
* Provides a guarded SQL console that blocks multiple statements and destructive keywords.

## Data Storage & Architecture

| Layer                     | Responsibility                                                                                        |
|---------------------------|-------------------------------------------------------------------------------------------------------|
| Streamlit UI              | Mode selection, session state, controls, previews, tables, charts, and downloads                      |
| Grok API              | xAI text, image, audio, embeddings, files, and Collections API contracts                              |
| Local processing          | Document extraction, cleaning, chunking, tokenization, similarity scoring, and response normalization |
| SQLite                    | Prompt records, imported analytical data, embeddings, metadata, and exception logging                 |
| xAI Files and Collections | Provider-hosted document lifecycle and managed retrieval resources                                    |
| Resources                 | Application images, avatars, favicon, and supporting static assets                                    |

Local prompt and data records persist in SQLite. Streamlit interaction state is session-scoped.
xAI-hosted files and Collections persist according to the xAI account and API lifecycle.

## API
[](https://github.com/is-leeroy-jenkins/quazar/blob/main/resources/images/donger-classmap.png)
___

## 🖥 Core Runtime Requirements

| Category                     | Component / Library           | Required          | Purpose / Notes                                                     |
|------------------------------|-------------------------------|-------------------|---------------------------------------------------------------------|
| **Core Runtime**             | Python                        | Yes               | Application runtime; Python 3.11 is recommended                     |
|                              | Streamlit                     | Yes               | Interactive web interface and session state                         |
|                              | pip and `venv`                | Yes               | Dependency installation and environment isolation                   |
| **Provider Integration**     | Project-local `grok` wrapper  | Yes               | xAI inference, media, embeddings, files, and Collections operations |
|                              | Project-local `boogr` package | Yes               | Structured errors and SQLite exception logging                      |
| **Data and Analytics**       | pandas                        | Yes               | Tables, import/export, profiling, and transformations               |
|                              | NumPy                         | Yes               | Vector and numerical operations                                     |
|                              | Plotly                        | Yes               | Interactive analytical visualizations                               |
|                              | SQLite                        | Built in          | Prompt, data, embedding, metadata, and log persistence              |
|                              | `sqlite-vec`                  | Feature-dependent | SQLite vector extension used by local vector operations             |
| **Documents and Embeddings** | PyMuPDF (`fitz`)              | Feature-dependent | PDF extraction and rendering                                        |
|                              | sentence-transformers         | Yes               | Local document and query embeddings                                 |
|                              | tiktoken                      | Yes               | Token counting and chunk sizing                                     |
|                              | openpyxl                      | Feature-dependent | Excel import and export through pandas                              |
| **Media**                    | Pillow and audio codecs       | Feature-dependent | Image handling and browser-compatible audio processing              |

Install the exact versions pinned by the repository’s `requirements.txt`. Provider model names and
capabilities can change independently of quazar; use models returned by the installed Grok wrapper
and enabled for the configured xAI account.

## Project Structure

```text
quazar/
├── app.py                  # Streamlit application and mode implementations
├── config.py               # Application constants, models, modes, paths, and help text
├── models.py               # Shared application data/configuration models
├── grok.py                 # Project-local xAI wrapper
├── requirements.txt        # Python dependencies
├── .streamlit/
│   └── config.toml         # Streamlit theme and runtime configuration
├── resources/              # Branding, images, avatars, setup guidance, and static assets
├── stores/
│   └── sqlite/
│       └── Data.db         # Default local application database
└── logging/                # Local exception-log storage
```

The actual repository may contain additional modules and documentation. Preserve the relative
paths configured in `config.py` when relocating application assets.

## Operational Considerations

* Validate model-generated conclusions against authoritative laws, regulations, policy documents,
  source systems, and responsible officials.
* Review retrieved citations and Collection results before relying on them in an official product.
* Do not upload classified, controlled, privileged, procurement-sensitive, personally identifiable,
  or otherwise restricted information unless the deployed environment and xAI account are formally
  authorized for that data.
* Protect API and management keys through environment variables or an approved secret store.
* Back up `stores/sqlite/Data.db` before schema changes or destructive administrative operations.
* Treat the built-in SQL safeguards as a user-interface control, not as a substitute for database
  permissions, backups, or deployment security.

## Disclaimer

quazar is an analytical support tool and is not an authoritative source of federal law, policy,
accounting treatment, budget authority, or legal advice. Outputs generated by large language models
and retrieved content should be independently reviewed and validated by qualified personnel before
use in official decisions, submissions, reports, or policy actions.

## 📝 License

quazar is distributed under the [MIT License](https://github.com/is-leeroy-jenkins/quazar/blob/main/LICENSE).
