# Voz do Cliente em Escala (VoC)

Pipeline híbrido para processar milhares ou milhões de avaliações e feedbacks de clientes, extraindo **temas**, **sentimentos por aspecto (ABSA)**, **causas-raiz**, **tendências setoriais** e **alertas automáticos** com controle rigoroso de **custo**, **LGPD** e **licenças**.

## Arquitetura Híbrida (onde gastar token com sentido)

1. **Ingestão Multi-Fonte & Governança de Licenças:** Schema canônico unificado (Polars/Parquet) com conectores para **Olist** (PT-BR), **Consumidor.gov.br** (contexto setorial + validação de dicionário de dados), **Amazon Reviews 2023** (streaming para teste de volume) e exportações proprietárias de clientes.
2. **Privacidade (LGPD) & Separação de Sinais:** Anonimização obrigatória de PII brasileiro (CPF, CNPJ, e-mail, telefone, CEP, endereços, nomes e pedidos) com bloqueio técnico (`UnredactedPIIError`) antes de qualquer chamada a LLM ou publicação. Nota numérica (`rating`) e sentimento textual são tratados como sinais separados para revelar detratores ocultos (ex.: nota 5 com texto negativo).
3. **Descoberta de Temas sem Custo por Avaliação:** Embeddings + BERTopic (com fallback escalável TF-IDF + MiniBatchKMeans); o LLM atua apenas na nomeação dos clusters e consolidação da taxonomia.
4. **Classificação em Lote (ABSA) + Fallback LLM:** Modelo leve classifica aspecto e sentimento em massa; somente casos ambíguos (baixa confiança) ou suspeitos de sarcasmo/gírias em PT-BR são roteados para o LLM, respeitando teto de orçamento (`max_llm_fallback_ratio`).
5. **Avaliação no Conjunto de Ouro (500 avaliações):** Amostragem estratificada e cálculo automatizado de **Precisão, Recall, F1 e Cohen's Kappa** por aspecto, além de recorte específico de **sarcasmo/gírias**.
6. **Causa-Raiz, Alertas e Painel:** Detector estatístico de anomalias por período/região/categoria, resumo executivo de causa-raiz via LLM e painel interativo em **Streamlit** com aviso explícito de **viés de amostra**.

## Início Rápido (com `uv`)

```bash
# 1. Criar ambiente e instalar dependências principais + testes
uv sync --extra dev

# 2. Executar fluxo completo de demonstração (gera dados PT-BR, Golden Set 500,
#    pipeline híbrido, benchmark de 10k avaliações e teste de volume de 100k linhas)
uv run voc demo

# 3. Abrir painel analítico Streamlit
uv run voc dashboard
```

### Extras Opcionais

```bash
# Para usar LLMs em nuvem (Gemini, OpenAI, Anthropic) via LiteLLM:
uv sync --extra llm

# Para usar BERTopic + sentence-transformers (acelerado na GPU NVIDIA):
uv sync --extra ml

# Para ativar NER de PII via Microsoft Presidio + spaCy PT-BR:
uv sync --extra lgpd
```

Copie `.env.example` para `.env` e configure `VOC_LLM_PROVIDER` (`ollama`, `gemini`, `openai`, `anthropic` ou `disabled` para execução offline/determinística).

## Comandos Principais com Dados Reais

```bash
# 1. Ingerir Olist (após baixar CSVs do Kaggle em data/raw/olist/)
uv run voc ingest-olist --raw-dir data/raw/olist --only-with-text

# 2. Gerar amostra estratificada anonimizada de 500 avaliações para rotulagem manual
uv run voc golden-sample --input-parquet data/interim/olist_canonical.parquet

# 3. Validar dicionário e ingerir Consumidor.gov.br (CSVs do dados.gov.br)
uv run voc ingest-consumidor --input-path data/raw/consumidor_gov

# 4. Rodar pipeline completo com Golden Set rotulado + Consumidor.gov.br
uv run voc run --reviews-path data/interim/olist_canonical.parquet

# 5. Rodar teste de escala/volume com recorte da Amazon Reviews 2023 (.jsonl ou .jsonl.gz)
uv run voc benchmark-volume data/raw/amazon/Electronics.jsonl.gz --max-rows 250000
```

## Documentação e Governança

- [docs/DATA_LICENSES.md](docs/DATA_LICENSES.md) — Matriz de licenças (separação entre bases de portfólio não comerciais e pipeline comercial).
- [docs/ANNOTATION_GUIDE.md](docs/ANNOTATION_GUIDE.md) — Guia de rotulagem do conjunto de ouro (500 avaliações).
- [docs/COST_BENCHMARK.md](docs/COST_BENCHMARK.md) — Relatório gerado automaticamente comparando custo/tokens em 10 mil avaliações e projeção para 1 milhão.
