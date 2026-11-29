# Voz do Cliente em Escala (VoC)

Pipeline híbrido para processar milhares ou milhões de avaliações e feedbacks de clientes, extraindo **temas**, **sentimentos por aspecto (ABSA)**, **causas-raiz**, **tendências setoriais** e **alertas automáticos** com controle rigoroso de **custo**, **LGPD** e **licenças**.

## Arquitetura Híbrida (onde gastar token com sentido)

1. **Ingestão Multi-Fonte & Governança de Licenças:** Schema canônico unificado (Polars/Parquet) com conectores para **Olist** (PT-BR), **Consumidor.gov.br** (contexto setorial `.csv`/`.zip` + validação de dicionário de dados), **Amazon Reviews 2023** (streaming gzip para teste de volume) e **dados proprietários de clientes** (`voc ingest-client` em modo `production`).
2. **Privacidade (LGPD) & Separação de Sinais:** Anonimização obrigatória de PII brasileiro (CPF, CNPJ, e-mail, telefone, CEP, endereços, nomes e pedidos) com bloqueio técnico (`UnredactedPIIError`) antes de qualquer chamada a LLM ou publicação. Nota numérica (`rating`) e sentimento textual são tratados como sinais separados para revelar detratores ocultos (ex.: nota 5 com texto negativo).
3. **Descoberta de Temas sem Custo por Avaliação:** Embeddings + BERTopic (com fallback escalável TF-IDF + MiniBatchKMeans); o LLM atua apenas na nomeação dos clusters e consolidação da taxonomia.
4. **Classificação em Lote (ABSA) + Fallback LLM:** Modelo leve classifica aspecto e sentimento em massa; somente casos ambíguos (baixa confiança) ou suspeitos de sarcasmo/gírias em PT-BR são roteados para o LLM com **JSON Schema estrito**, respeitando teto de orçamento (`max_llm_fallback_ratio`).
5. **Avaliação no Conjunto de Ouro (500 avaliações):** Amostragem estratificada, interface web de rotulagem (`voc labeler`) e cálculo automatizado de **Precisão, Recall, F1 e Cohen's Kappa** por aspecto, além de recorte específico de **sarcasmo/gírias**.
6. **Causa-Raiz, Alertas e Painel:** Detector estatístico de anomalias por período/região/categoria, resumo executivo de causa-raiz via LLM, exportação de boletim Markdown / disparo para **Webhook (Slack/Teams)** e painel interativo em **Streamlit** com aviso explícito de **viés de amostra**.

## Benchmarks Reais Validados

- **Economia de Tokens (10 mil → 1 milhão):** `-90,2%` frente a LLM puro 1-a-1 ([docs/COST_BENCHMARK.md](docs/COST_BENCHMARK.md)).
- **Teste de Volume Real (Amazon Reviews 2023 — 100.000 avaliações):** `19,83 s` (**5.042,8 avaliações/s**) com pico de apenas **`24,15 MB`** de memória ([docs/VOLUME_BENCHMARK.md](docs/VOLUME_BENCHMARK.md)).
- **LLM Local (Ollama `gemma4:12b` em GPU RTX 3070):** Validado com JSON Schema estrito (`think: false`) em sarcasmo PT-BR (~134 tokens totais por caso ambíguo).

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

### Ativar LLM Local (Ollama) ou API em Nuvem

Copie `.env.example` para `.env` e configure:

```env
# Exemplo com Ollama local (gemma4:12b já testado com JSON Schema estrito)
VOC_LLM_PROVIDER=ollama
VOC_LLM_MODEL=ollama/gemma4:12b
```

Teste a conexão com `uv run voc check-llm`. Para APIs em nuvem (Gemini, OpenAI, Anthropic), instale `uv sync --extra llm`; para BERTopic na GPU, `uv sync --extra ml`; para Presidio NER, `uv sync --extra lgpd`.

## Comandos Principais (Dados Reais e Produção)

```bash
# --- Dados abertos (Portfólio / Benchmark) ---
uv run voc download-amazon --category Gift_Cards --max-rows 100000 --output data/raw/amazon/gift_cards_100k.jsonl
uv run voc benchmark-volume data/raw/amazon/gift_cards_100k.jsonl --max-rows 100000 --chunk-size 25000

uv run voc download-consumidor --output-dir data/raw/consumidor_gov --max-files 1
uv run voc ingest-consumidor --input-path data/raw/consumidor_gov

uv run voc ingest-olist --raw-dir data/raw/olist --only-with-text
uv run voc golden-sample --input-parquet data/interim/olist_canonical.parquet
uv run voc labeler  # Abre interface web para rotular as 500 avaliações do Golden Set

# --- Modo Produção (Dados Proprietários do Cliente: SAC / NPS / Marketplaces) ---
uv run voc ingest-client caminho/para/sac_cliente.csv --text-col comentario --rating-col nota --company "MinhaMarca"
uv run voc run --reviews-path data/interim/client_canonical.parquet
uv run voc notify-alerts --webhook-url https://hooks.slack.com/services/...
```

## Documentação e Governança

- [docs/DATA_LICENSES.md](docs/DATA_LICENSES.md) — Matriz de licenças (separação entre bases de portfólio não comerciais e pipeline comercial).
- [docs/ANNOTATION_GUIDE.md](docs/ANNOTATION_GUIDE.md) — Guia de rotulagem do conjunto de ouro (500 avaliações).
- [docs/COST_BENCHMARK.md](docs/COST_BENCHMARK.md) — Relatório de benchmark de custo (10k → 1M).
- [docs/VOLUME_BENCHMARK.md](docs/VOLUME_BENCHMARK.md) — Relatório real de vazão e memória na Amazon Reviews 2023.
