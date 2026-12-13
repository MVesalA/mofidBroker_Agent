# AI-Powered Investment Assistant for Mofid Brokerage

An intelligent, modular investment assistant designed to interact with Iran's financial markets through Mofid Brokerage services. The project integrates a locally hosted Large Language Model (LLM) with brokerage data and tools through the Model Context Protocol (MCP).

The primary goal is to build an extensible AI-powered environment for retrieving market information, analyzing financial assets, evaluating investment risks, and supporting data-driven investment decisions.

> **Project Status:** Work in Progress 🚧

## Overview

This project aims to develop a local-first AI investment assistant that combines natural language interaction, financial market data, and analytical tools in a unified architecture.

Instead of relying solely on an LLM's internal knowledge, the assistant can interact with external tools to retrieve real market information and use it as the basis for its responses.

The system is being developed with an emphasis on:

- Local LLM inference and data privacy.
- Modular and extensible software architecture.
- Real-time and historical market data retrieval.
- Tool-based AI orchestration.
- Financial analysis and risk management.
- Interactive interfaces for investment research.

## Architecture

The current architecture consists of the following main components:

```text
                    User
                     |
                     v
             Conversation Manager
                     |
                     v
                 Core Agent
                     |
          +----------+----------+
          |                     |
          v                     v
      LLM Manager          Memory Manager
          |                     |
          v                     |
      GPT-OSS-20B <--------------+
      (LM Studio)
          |
          v
       Tool Manager
          |
          v
       MCP Client
          |
          v
   Mofid Brokerage MCP Server
          |
     +----+----+
     |    |    |
     v    v    v
   Search History Market
```

### Core Components

| Component | Responsibility |
|---|---|
| LLM Manager | Manages communication with the locally hosted language model. |
| Core Agent | Handles user requests, reasoning, and tool invocation. |
| Tool Manager | Discovers and manages available MCP tools. |
| Memory Manager | Maintains conversation history and context. |
| Conversation Manager | Manages multiple independent conversations and their agents. |
| MCP Client | Establishes communication with brokerage tools. |

## Technology Stack

- **Python** — Core development and orchestration.
- **Jupyter Notebook** — Development, experimentation, and testing environment.
- **GPT-OSS-20B** — Local language model.
- **LM Studio** — Local LLM inference server.
- **Model Context Protocol (MCP)** — Standardized communication between the AI agent and external tools.
- **Mofid Brokerage MCP Server** — Access to brokerage-related market data and services.

## Implemented Features

The following capabilities have been implemented and tested:

- [x] Connection to the Mofid brokerage MCP server.
- [x] Integration with market search tools (`br_search`).
- [x] Historical market data retrieval (`br_history`).
- [x] Market information retrieval (`br_market`).
- [x] Modular tool management through `ToolManager`.
- [x] Generalized AI agent with MCP tool-calling capabilities.
- [x] Conversation history management through `MemoryManager`.
- [x] Multiple independent conversations through `ConversationManager`.
- [x] Persistent MCP session during the interactive chat loop.

## Planned Features

The project is being developed incrementally. The next development stages include:

### 1. Financial Data Analysis

- Historical price and return analysis.
- Custom asset selection and date ranges.
- Comparative analysis of stocks and other financial instruments.
- Financial indicators and statistical analysis.

### 2. Risk Management

- Value at Risk (VaR).
- Conditional Value at Risk (CVaR).
- Volatility modeling.
- Maximum Drawdown analysis.
- Portfolio-level risk assessment.

### 3. Investment Research

- Stock screening and ranking.
- Asset comparison.
- Fundamental and technical analysis.
- Data-driven investment research.

### 4. User Interfaces

- Interactive financial analysis inside Jupyter Notebook.
- A Streamlit-based application.
- Dedicated dashboards for asset selection, market monitoring, and risk analysis.

### 5. Future Development

- Persistent conversation and data storage.
- Integration of additional financial data sources.
- Portfolio optimization.
- More advanced AI agents and analytical workflows.

## Development Philosophy

The project follows a modular, incremental development approach.

The initial priority is to establish a reliable architecture for communication between the LLM, Python orchestration layer, MCP tools, and conversation management system.

Advanced financial analytics and additional interfaces will be integrated after the core architecture has been reviewed and stabilized.

The system is intended to serve as an extensible research and investment-support platform rather than a fully autonomous trading system.

## Disclaimer

This project is intended for educational, research, and investment-analysis purposes.

The information and analytical outputs generated by the system should not be considered financial advice or guaranteed investment recommendations.

Users should independently verify financial data and evaluate investment decisions.

## License

License information will be added in a future release.
