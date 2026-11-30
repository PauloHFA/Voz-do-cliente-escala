# Voz do Cliente em Escala (VoC)

[![CI](https://github.com/PauloHFA/Voz-do-cliente-escala/actions/workflows/ci.yml/badge.svg)](https://github.com/PauloHFA/Voz-do-cliente-escala/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![Polars](https://img.shields.io/badge/engine-Polars%20%2B%20PyArrow-orange.svg)
![Streamlit](https://img.shields.io/badge/dashboard-Streamlit%20%2B%20Plotly-ff4b4b.svg)
![Ruff](https://img.shields.io/badge/lint-Ruff-261230.svg)

Pipeline híbrido de engenharia de dados e NLP/LLM projetado para processar **de milhares a milhões de avaliações e feedbacks de clientes**, extraindo automaticamente **temas**, **sentimento por aspecto (ABSA)**, **causas-raiz**, **tendências setoriais** e **alertas de anomalias**, com governança técnica de **LGPD**, **licenças** e **orçamento de tokens**.

---

## Por que este projeto existe?

Empresas de e-commerce, varejo e serviços acumulam volumes massivos de texto livre em avaliações de marketplaces, tickets de SAC e comentários de NPS. Na prática, existem três gargalos recorrentes ao transformar esse volume em decisão:

1. **Olhar apenas a nota média esconde problemas reais:** clientes frequentemente dão nota `4` ou `5` enquanto relatam atrasos, embalagem avariada ou ironia no texto (*detratores ocultos*).
2. **Enviar milhões de textos 1-a-1 para um LLM grande é inviável:** uma passada simples com ~150 tokens de entrada e ~100 de saída em 1 milhão de avaliações consome **~250 milhões de tokens** (sem contar revisões e reprocessamentos).
3. **Riscos jurídicos e metodológicos ignorados:** comentários reais contêm dados pessoais (CPF, telefone, e-mail, endereço, nome) protegidos pela **LGPD**, muitas bases abertas são **não comerciais**, sarcasmo/gírias em português derrubam classificadores simples e avaliações espontâneas sofrem de **viés de amostra**.

O **Voz do Cliente em Escala** resolve esses gargalos com uma **arquitetura híbrida orientável por evidências**: modelos locais leves processam o volume em massa, enquanto o LLM entra **apenas onde gera alto retorno** — nomeação de taxonomia, resolução de casos ambíguos/sarcasmo e síntese executiva de causa-raiz.

---

## Como funciona (Arquitetura Híbrida)

```mermaid
flowchart TD
    subgraph Fontes["1. Ingestão Multi-Fonte e Licenças"]
        F1["Olist (PT-BR / Portfólio)"] --> S["Schema Canônico + Validador de Licença"]
        F2["Amazon 2023 (Streaming / Escala)"] --> S
        F3["Dados do Cliente (SAC / NPS / Produção)"] --> S
        F4["Consumidor.gov.br (Indicadores Setoriais)"] --> SEC["Base Setorial Ponderada"]
    end

    subgraph LGPD["2. Privacidade (LGPD) e Sinais"]
        S --> P["PIIScrubber: CPF, CNPJ, Telefone, E-mail, CEP, Endereço, Nome, Pedido"]
        P --> SIG["Separação de Sinais: Nota Numérica vs. Texto Limpo"]
    end

    subgraph Hibrido["3. Inteligência Híbrida (Custo Controlado)"]
        SIG --> T["Descoberta de Temas (BERTopic ou TF-IDF + MiniBatchKMeans)"]
        T --> TAX["LLM na Taxonomia (1 chamada por cluster)"]
        TAX --> CLF["Classificador Leve em Lote (ABSA: Aspecto + Sentimento)"]
        CLF --> GATE{"Confiança >= Limiar e Sem Sarcasmo?"}
        GATE -- "Sim (~80%+)" --> OUT["Predição Consolidada + Divergência Nota x Texto"]
        GATE -- "Não (Ambíguo / Sarcasmo)" --> LLM["Fallback LLM (JSON Schema Estrito + Guarda LGPD)"]
        LLM --> OUT
    end

    subgraph Eval["4. Qualidade Científica"]
        GS["Conjunto de Ouro (500 reviews rotuladas)"] --> MET["Precisão, Recall, F1, Cohen's Kappa + Fatia Sarcasmo"]
        OUT --> MET
    end

    subgraph Entrega["5. Causa-Raiz, Alertas e Painel"]
        OUT --> AGG["Séries Temporais (Região / Categoria / Overall)"]
        SEC --> AGG
        AGG --> ALT["Detector de Anomalias (Variação % + Z-Score)"]
        ALT --> RC["LLM: Síntese de Causa-Raiz (Amostras Anonimizadas)"]
        RC --> UI["Painel Streamlit (5 Abas) + Boletim Markdown / Webhook"]
        MET --> UI
    end
```

### As 6 etapas do pipeline

| Etapa | Papel técnico | Onde entra LLM? |
| :--- | :--- | :--- |
| **1. Ingestão & Licenças** | Normaliza fontes distintas para um schema canônico Parquet e bloqueia bases não comerciais em modo `production` (`LicenseComplianceError`). | Nenhum |
| **2. LGPD & Sinais** | Mascara PII brasileiro (`PIIScrubber` + suporte opcional a Microsoft Presidio) e separa nota numérica do sentimento textual. `text_raw` é removido antes da publicação. | Bloqueio obrigatório (`UnredactedPIIError`) antes de qualquer prompt |
| **3. Descoberta de Temas** | Agrupa avaliações sem custo por registro via **BERTopic** (embeddings multilíngues na GPU) ou **TF-IDF + MiniBatchKMeans** (rápido em CPU). | **1 chamada por cluster** para nomear o tema e vinculá-lo à taxonomia |
| **4. Classificação ABSA Híbrida** | Classifica aspecto e sentimento em massa com classificador leve (léxico PT-BR com fronteiras `\b...\b` ou modelo supervisionado `TF-IDF + LogisticRegression` treinado em split estratificado do conjunto de ouro). | **Somente na cauda difícil** (confiança `< 0.72` ou sarcasmo/gírias PT-BR), respeitando teto de orçamento (`max_llm_fallback_ratio`) |
| **5. Avaliação (Golden Set)** | Mede **Precisão, Recall, F1 e Cohen's Kappa** por aspecto e sentimento em ~500 avaliações rotuladas, com fatias dedicadas para **sarcasmo/gírias** e **discordância nota × texto**. | Nenhum |
| **6. Causa-Raiz, Alertas & Painel** | Detecta disparos de reclamações por **região**, **categoria** e **visão geral (`overall`)** usando variação percentual sobre janela móvel + z-score; cruza com o setor via Consumidor.gov.br. | **1 chamada por alerta** para resumir causa-raiz e explicar o que mudou |

---

## Separação Produto Comercial vs. Portfólio

Um dos princípios centrais deste projeto é a separação jurídica entre **o produto** e **as bases de demonstração**:

- **Em produto comercial (`mode="production"`):** o produto é o **pipeline**. Os dados pertencem exclusivamente ao cliente (exportações de SAC, comentários de NPS e integrações via APIs oficiais com credenciais do próprio cliente). O sistema **não faz raspagem (*scraping*)** de terceiros (Reclame Aqui, Mercado Livre, Google Play/App Store de apps de terceiros).
- **Em portfólio e benchmark (`mode="portfolio"` / `"benchmark"`):** utilizamos bases abertas devidamente documentadas em [docs/DATA_LICENSES.md](docs/DATA_LICENSES.md). O manifesto [configs/data_licenses.yaml](configs/data_licenses.yaml) é validado automaticamente em tempo de execução — tentar rodar Olist ou Amazon 2023 em modo `production` gera erro bloqueante.

| Base | Papel no Projeto | Conteúdo | Licença | Permitida em Produção? |
| :--- | :--- | :--- | :--- | :---: |
| **Olist (Kaggle)** | Aspectos, sentimento, causas-raiz e Golden Set em PT-BR | ~100 mil pedidos (99.224 avaliações nota 1–5 + texto livre) | CC BY-NC-SA 4.0 | Não (apenas portfólio/testes) |
| **Consumidor.gov.br (Senacon)** | Contexto setorial e taxonomia real de problemas | >11,4M atendimentos estruturados e anonimizados (`.csv`/`.zip`) | CC BY 4.0 | Sim (com atribuição) |
| **Amazon Reviews 2023 (McAuley Lab)** | Teste real de volume e memória em streaming | 571,5M avaliações em inglês (recorte via streaming gzip) | Termos do projeto | Não sem revisão |
| **Dados do Cliente (`voc ingest-client`)** | Operação comercial real | Tickets SAC, NPS, avaliações via API oficial do cliente | Proprietária (DPA) | **Sim** |

---

## Decisões de Engenharia e Cuidados Implementados

| Risco | Como o código mitiga |
| :--- | :--- |
| **Vazamento de PII (LGPD)** | `PIIScrubber` mascara CPF, CNPJ, telefone BR, e-mail, CEP, endereço, nomes próprios e números de pedido antes de qualquer modelo. `LLMClient` bloqueia envios com `UnredactedPIIError` e `pipeline.py` remove `text_raw` das tabelas publicadas. |
| **Sarcasmo e gírias em PT-BR** | Marcadores específicos em português + detecção de contraste irônico rebaixam a confiança propositalmente, roteando esses casos ao LLM e reportando métricas numa fatia dedicada do Golden Set. |
| **Nota e texto discordando** | Nota numérica (`rating_signal`) e sentimento textual (`sentiment`) são armazenados separadamente; divergências (`nota_alta_texto_negativo` e `nota_baixa_texto_positivo`) são contabilizadas como achado executivo. |
| **Viés de amostra** | Todo painel (`app/dashboard.py`), metadado (`run_metadata.json`) e boletim de alertas (`alerts_digest.md`) exibe aviso metodológico explícito lembrando que extremos de satisfação avaliam com muito mais frequência. |
| **Explosão de memória em escala** | Ingestão e benchmark da Amazon Reviews 2023 usam streaming gzip + `pyarrow.parquet.ParquetWriter` em chunks, mantendo uso de RAM constante. |
| **Segurança de arquivos** | Extração de `.zip` do Consumidor.gov.br bloqueia *Zip Slip* (`..` e caminhos absolutos); o rotulador web (`app/labeler.py`) restringe leitura/escrita ao diretório `data/golden_set/`. |

---

## Resultados e Benchmarks Reais Medidos

Todos os números abaixo foram executados e medidos neste repositório:

### 1. Eficiência de Custo (Amostra de 10.000 → Projeção para 1.000.000 avaliações)
Relatório completo gerado automaticamente em [docs/COST_BENCHMARK.md](docs/COST_BENCHMARK.md):

| Métrica | Pipeline Híbrido | Baseline LLM Puro (1-a-1) | Economia |
| :--- | ---: | ---: | ---: |
| **Tokens (10.000 avaliações)** | 246.820 | 2.500.000 | **-90,1%** |
| **Custo estimado (10.000 avaliações)** | US$ 0,0525 | US$ 0,8250 | **-93,6%** |
| **Projeção 1.000.000 avaliações (tokens)** | 24.682.000 | 250.000.000 | **-90,1%** |
| **Projeção 1.000.000 avaliações (USD)** | **US$ 5,25** | **US$ 82,50** | **-93,6%** |

*Tarifas de referência configuráveis via `.env`: US$ 0,15 / 1M tokens de entrada e US$ 0,60 / 1M tokens de saída; baseline puro baseado em 150 tokens entrada + 100 saída por avaliação.*

### 2. Teste de Volume Real — Amazon Reviews 2023 (McAuley Lab)
Relatório completo em [docs/VOLUME_BENCHMARK.md](docs/VOLUME_BENCHMARK.md):
- **Amostra real ingerida via streaming HTTP:** `100.000` avaliações reais (`Gift_Cards.jsonl.gz`)
- **Tempo total (ingestão + LGPD + ABSA em lote em 4 chunks de 25k):** `19,83 s`
- **Vazão média:** **`5.042,8 avaliações/segundo`**
- **Pico de memória Python (`tracemalloc`):** **`24,15 MB`** (projeção linear para 1 milhão de avaliações: ~3,3 minutos com RAM constante)
- **PII real detectado e mascarado nos textos:** `27` ocorrências

### 3. Inferência Local com Ollama (`gemma4:12b` em GPU RTX 3070)
- Validado com **JSON Schema estrito** (`format` derivado automaticamente e `think: false`) sobre sarcasmo PT-BR (*"Parabéns pela agilidade, só demorou 40 dias pra entregar, uma maravilha sqn kkkk"*): retorno exato `{'aspect': 'entrega', 'sentiment': 'negativo', 'confidence': 0.98}` usando apenas `102` tokens de entrada e `32` de saída.

### 4. Qualidade de Software
- **Lint:** `uv run ruff check src tests app` → **0 erros**
- **Testes automatizados:** `uv run pytest -v` → **18/18 testes passando** (LGPD, *Zip Slip*, licenças, word boundaries, Olist, Amazon `.jsonl.gz`, Consumidor.gov, split estratificado, anomalias `overall`, média ponderada, benchmark USD e Webhook).

---

## Estrutura do Repositório

```text
Voz-do-cliente-escala/
├── .github/workflows/ci.yml        # CI automático (Ruff + Pytest a cada push/PR)
├── app/
│   ├── dashboard.py                # Painel interativo Streamlit (5 abas + cache)
│   └── labeler.py                  # Mini-app web para rotular o Golden Set (500 reviews)
├── configs/
│   ├── pipeline.yaml               # Limiares de confiança, alertas, privacidade e benchmark
│   ├── taxonomy.yaml               # Aspectos canônicos, léxicos PT-BR e mapeamento Consumidor.gov
│   └── data_licenses.yaml          # Manifesto técnico de licenças e bloqueio comercial
├── docs/
│   ├── DATA_LICENSES.md            # Governança formal de licenças
│   ├── ANNOTATION_GUIDE.md         # Guia de rotulagem do conjunto de ouro
│   ├── COST_BENCHMARK.md           # Benchmark de tokens e USD (10k -> 1M)
│   └── VOLUME_BENCHMARK.md         # Benchmark real na Amazon Reviews 2023 (100k)
├── src/voc/
│   ├── config.py                   # Carregamento de YAMLs, .env e mapa UF -> Região
│   ├── schemas.py                  # Contratos Pydantic e schema canônico
│   ├── pipeline.py                 # Orquestrador ponta a ponta + split estratificado
│   ├── cli.py                      # Interface de linha de comando (`voc`)
│   ├── ingestion/                  # olist.py, consumidor_gov.py, amazon.py, client_csv.py,
│   │                               # downloader.py, licenses.py, demo_data.py
│   ├── privacy/                    # pii.py (LGPD) e signals.py (divergência nota x texto)
│   ├── topics/                     # discovery.py (BERTopic / TF-IDF + KMeans + LLM)
│   ├── classification/             # hybrid_absa.py (lote + fallback seletivo LLM)
│   ├── evaluation/                 # golden_set.py (Kappa/F1/sarcasmo) e benchmark.py
│   ├── insights/                   # alerts.py (anomalias/causa-raiz) e notifier.py (Webhook/MD)
│   └── utils/                      # llm.py (Ollama / LiteLLM / offline + guarda LGPD)
├── tests/                          # 18 testes unitários, integrados e de regressão
├── .env.example                    # Modelo de configuração de provedor LLM e tarifas
└── pyproject.toml                  # Dependências gerenciadas via uv
```

---

## Instalação e Início Rápido

### Pré-requisitos
- Python `3.11+`
- [`uv`](https://docs.astral.sh/uv/) (gerenciador rápido de ambientes e pacotes Python)

### 1. Instalar dependências

```bash
git clone https://github.com/PauloHFA/Voz-do-cliente-escala.git
cd Voz-do-cliente-escala

# Núcleo do pipeline, painel Streamlit e testes
uv sync --extra dev
```

#### Extras opcionais (instale conforme a necessidade)

```bash
uv sync --extra llm   # APIs de LLM em nuvem via LiteLLM (Gemini, OpenAI, Anthropic)
uv sync --extra ml    # BERTopic + sentence-transformers (recomendado com GPU NVIDIA/CUDA)
uv sync --extra lgpd  # NER adicional de PII com Microsoft Presidio + spaCy PT-BR
```

### 2. Rodar a demonstração completa ponta a ponta

```bash
# Gera base PT-BR realista + Consumidor.gov + Golden Set 500 + pipeline híbrido
# + avaliação + benchmark de 10k avaliações + teste de volume em chunks
uv run voc demo

# Abre o painel interativo no navegador (http://localhost:8501)
uv run voc dashboard
```

---

## Configurando um LLM Real (Local ou Nuvem)

Por padrão (`VOC_LLM_PROVIDER=disabled`), o pipeline roda 100% offline usando fallbacks determinísticos — ideal para desenvolvimento, CI e testes rápidos. Para ativar um LLM real:

1. Copie `.env.example` para `.env`.
2. Escolha o provedor desejado:

```env
# Opção A — Ollama local (ex.: gemma4:12b ou llama3.1:8b na sua GPU)
VOC_LLM_PROVIDER=ollama
VOC_LLM_MODEL=ollama/gemma4:12b
OLLAMA_API_BASE=http://localhost:11434

# Opção B — Gemini API (instale `uv sync --extra llm`)
# VOC_LLM_PROVIDER=gemini
# VOC_LLM_MODEL=gemini/gemini-2.5-flash
# GEMINI_API_KEY=sua_chave_aqui

# Opção C — OpenAI API (instale `uv sync --extra llm`)
# VOC_LLM_PROVIDER=openai
# VOC_LLM_MODEL=openai/gpt-4o-mini
# OPENAI_API_KEY=sua_chave_aqui
```

3. Valide a conexão:

```bash
uv run voc check-llm
```

---

## Guias de Execução com Dados Reais

### Fluxo 1 — Portfólio Completo (Olist + Golden Set + Consumidor.gov.br + Amazon 2023)

```bash
# 1. Olist (baixe 'olistbr/brazilian-ecommerce' no Kaggle para data/raw/olist/ ou use `voc download-olist`)
uv run voc ingest-olist --raw-dir data/raw/olist --only-with-text

# 2. Gerar amostra estratificada anonimizada (500 avaliações) e rotular pela interface web
uv run voc golden-sample --input-parquet data/interim/olist_canonical.parquet
uv run voc labeler   # abre http://localhost:8502 seguindo docs/ANNOTATION_GUIDE.md

# 3. Consumidor.gov.br (baixe .csv ou .zip em consumidor.gov.br/pages/dadosabertos/externo/ ou use `voc download-consumidor`)
uv run voc ingest-consumidor --input-path data/raw/consumidor_gov

# 4. Rodar pipeline completo (adicione --train-on-golden-split para treinar o classificador leve em split 60/40 estratificado)
uv run voc run --reviews-path data/interim/olist_canonical.parquet --train-on-golden-split

# 5. Teste real de escala com recorte streaming da Amazon Reviews 2023 (sem baixar GBs)
uv run voc download-amazon --category Gift_Cards --max-rows 100000 --output data/raw/amazon/gift_cards_100k.jsonl
uv run voc benchmark-volume data/raw/amazon/gift_cards_100k.jsonl --max-rows 100000 --chunk-size 25000
```

### Fluxo 2 — Modo Produção (Dados Proprietários do Cliente: SAC / NPS)

```bash
# 1. Ingerir exportação própria do cliente (validada como commercial_use_allowed=true)
uv run voc ingest-client caminho/sac_cliente.csv \
  --text-col comentario \
  --rating-col nota \
  --date-col data \
  --state-col uf \
  --category-col categoria \
  --company "MinhaMarca"

# 2. Executar o pipeline híbrido
uv run voc run --reviews-path data/interim/client_canonical.parquet

# 3. Exportar boletim Markdown e disparar alertas críticos para Slack / Teams / Webhook
uv run voc notify-alerts --min-severity media --webhook-url https://hooks.slack.com/services/...
```

### Referência Rápida da CLI (`voc`)

| Comando | O que faz |
| :--- | :--- |
| `voc demo` | Executa o fluxo completo ponta a ponta em base PT-BR realista |
| `voc dashboard` | Inicia o painel executivo Streamlit (`:8501`) |
| `voc labeler` | Inicia o rotulador web do Conjunto de Ouro (`:8502`) |
| `voc check-llm` | Testa conexão e disponibilidade do modelo configurado no `.env` |
| `voc download-amazon` | Baixa recorte controlado da Amazon Reviews 2023 via streaming gzip |
| `voc download-consumidor` | Consulta a listagem oficial de dados abertos do Consumidor.gov.br |
| `voc download-olist` | Baixa o Olist via Kaggle CLI (quando `~/.kaggle/kaggle.json` está configurado) |
| `voc ingest-olist` | Converte os CSVs do Olist (com join de UF/região e categoria) para Parquet canônico |
| `voc ingest-consumidor` | Inspeciona o dicionário de dados e agrega `.csv`/`.zip` do Consumidor.gov.br |
| `voc ingest-client` | Ingere CSV/Parquet proprietário do cliente em modo `production` |
| `voc golden-sample` | Gera amostra estratificada de 500 avaliações anonimizadas para rotulagem |
| `voc run` | Executa todas as etapas do pipeline híbrido sobre um Parquet canônico |
| `voc benchmark-volume` | Executa teste de vazão e pico de RAM em chunks (leitura única) |
| `voc notify-alerts` | Gera boletim executivo em Markdown e envia alertas via Webhook |

---

## O que o Painel Analítico (`app/dashboard.py`) Exibe

O painel conta com filtros interativos por **Região**, **Aspecto** e **Sentimento Textual**, banner permanente com **aviso de viés de amostra**, rastreabilidade de licenças/PII e 5 abas:

1. **Visão Executiva & 3 Achados:** KPIs principais, os 3 achados mais relevantes respaldados por evidências anonimizadas e evolução semanal de sentimento.
2. **Aspectos, Temas & Nota × Texto:** barras empilhadas por aspecto, matriz de calor **Nota Numérica × Sentimento Textual**, tabela de detratores ocultos e clusters descobertos.
3. **Alertas & Causas-Raiz:** cartões priorizados por severidade (`alta`, `media`, `baixa`) com variação percentual, z-score, diagnóstico de causa-raiz e amostras anonimizadas.
4. **Contexto Setorial (Consumidor.gov.br):** volume de atendimentos por aspecto mapeado e gráfico ponderado de *Taxa de Resolução vs. Nota Média* por segmento.
5. **Qualidade (Golden Set) & Custos:** Cohen's Kappa, Precisão/Recall/F1 por aspecto, fatia dedicada de sarcasmo/gírias, comparativo de custo 10k → 1M e telemetria do teste de volume.

---

## Desenvolvimento e Testes

```bash
# Lint e checagem de estilo
uv run ruff check src tests app

# Suíte completa de testes (18 testes unitários, integrados e de regressão)
uv run pytest -v
```

---

## Documentação Complementar

- [docs/DATA_LICENSES.md](docs/DATA_LICENSES.md) — Matriz de licenças e separação produto vs. portfólio.
- [docs/ANNOTATION_GUIDE.md](docs/ANNOTATION_GUIDE.md) — Protocolo de amostragem estratificada e rotulagem do Conjunto de Ouro.
- [docs/COST_BENCHMARK.md](docs/COST_BENCHMARK.md) — Benchmark de tokens e custo USD (10k → 1M).
- [docs/VOLUME_BENCHMARK.md](docs/VOLUME_BENCHMARK.md) — Benchmark real de vazão e RAM na Amazon Reviews 2023.
- [Voz do Cliente em Escala — Viabilidade e Plano.pdf](Voz%20do%20Cliente%20em%20Escala%20%E2%80%94%20Viabilidade%20e%20Plano.pdf) — Documento original de viabilidade e arquitetura do projeto.
