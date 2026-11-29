# Benchmark Real de Volume e Memória — Amazon Reviews 2023

> Validação de escalabilidade em streaming (chunks) executada diretamente sobre dados reais do **McAuley Lab — Amazon Reviews 2023**.

## Configuração do Teste

- **Fonte:** `Amazon Reviews 2023` (`Gift_Cards.jsonl.gz` via streaming HTTP oficial do McAuley Lab)
- **Amostra real ingerida:** `100.000` avaliações reais
- **Tamanho do chunk:** `25.000` registros por lote (`4` chunks)
- **Etapas executadas por chunk:** ingestão streaming → anonimização LGPD (`PIIScrubber`) → classificação ABSA em lote + separação de sinais nota × texto

## Resultados Medidos

| Métrica | Valor Real Medido |
| :--- | ---: |
| **Total de avaliações reais processadas** | `100.000` |
| **Tempo total de execução** | `19,83 s` |
| **Vazão média (throughput)** | **`5.042,8 avaliações/segundo`** |
| **Pico de memória Python (`tracemalloc`)** | **`24,15 MB`** |
| **Ocorrências reais de PII mascaradas** | `27` |
| **Projeção linear para 1.000.000 avaliações** | **~3,3 minutos** com memória constante (< 30 MB) |

## Reprodução

```powershell
uv run voc download-amazon --category Gift_Cards --max-rows 100000 --output data/raw/amazon/gift_cards_100k.jsonl
uv run voc benchmark-volume data/raw/amazon/gift_cards_100k.jsonl --max-rows 100000 --chunk-size 25000
```
