# Relatório de Benchmark de Custo e Vazão — Voz do Cliente em Escala

> Medição realizada em **10,000 avaliações** antes do planejamento orçamentário para 1 milhão de avaliações.

## Resumo Executivo

| Métrica | Pipeline Híbrido | Baseline LLM Puro (1-a-1) | Economia / Ganho |
| :--- | ---: | ---: | ---: |
| **Tokens na amostra (10,000)** | 246,820 | 2,500,000 | **-90.1%** |
| **Custo estimado na amostra (USD)** | US\$0.0525 | US\$0.8250 | **-93.6%** |
| **Projeção 1.000.000 avaliações (tokens)** | 24,682,000 | 250,000,000 | **-90.1%** |
| **Projeção 1.000.000 avaliações (USD)** | US\$5.25 | US\$82.50 | **-93.6%** |

## Telemetria Operacional

- **Taxa de fallback para LLM:** `19.43%` (1,943 de 10,000 avaliações)
- **Tempo total (LGPD + Tópicos + ABSA Híbrido):** `1.98 s`
- **Vazão média:** `5,061.7 avaliações/segundo`
- **Tarifas de referência aplicadas:** entrada US\$0.15/1M tokens | saída US\$0.6/1M tokens
- **Modo LLM na execução:** `disabled` (`ollama/llama3.1:8b`)
