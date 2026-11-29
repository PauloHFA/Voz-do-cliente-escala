# Guia de Anotação — Conjunto de Ouro (Golden Set)

Este guia padroniza a rotulagem manual de **500 avaliações do Olist** usadas para medir a qualidade real do pipeline (**Precisão, Recall, F1 e Cohen's Kappa**).

## 1. Estratégia de Amostragem (500 avaliações)

Para evitar viés de uma única faixa de nota e garantir cobertura de casos difíceis, a amostragem é estratificada via `voc golden-sample`:
- **Notas 1 e 2 (40% — 200 avaliações):** maior densidade de problemas, causas-raiz e múltiplos aspectos.
- **Nota 3 (20% — 100 avaliações):** região mais ambígua (elogio + reclamação, tom neutro).
- **Notas 4 e 5 (40% — 200 avaliações):** inclui busca ativa por **divergência nota × texto** (ex.: nota 5 com reclamação de atraso) e sarcasmo.
- **Filtro mínimo:** comentários não vazios com ≥ 10 caracteres, já **anonimizados** pelo módulo LGPD.

## 2. Esquema de Rotulagem (Colunas do CSV)

| Coluna | Valores Permitidos | Descrição |
| :--- | :--- | :--- |
| `review_id` | string | Identificador único da avaliação |
| `rating` | `1..5` | Nota original do cliente (apenas referência; **não** usar como substituto do sentimento textual) |
| `text_clean` | string | Comentário já higienizado (sem PII) |
| `true_aspect` | `entrega`, `qualidade_produto`, `embalagem`, `atendimento`, `preco_cobranca`, `outros` | Aspecto **principal** abordado no comentário |
| `true_secondary_aspects` | lista separada por `;` (opcional) | Aspectos secundários presentes na mesma frase |
| `true_sentiment` | `positivo`, `neutro`, `negativo` | Sentimento **exclusivamente do texto**, ignorando a nota |
| `is_sarcasm_or_slang` | `0` ou `1` | Marque `1` se houver ironia, sarcasmo, gíria regional ou humor crítico em PT-BR |
| `notes` | string (opcional) | Observação do anotador para casos ambíguos |

## 3. Regras de Ouro para Casos Difíceis

1. **Separação Nota vs. Texto:** Se o cliente deu nota `5`, mas escreveu *"Produto veio quebrado, péssimo"*, marque `true_sentiment = negativo` e `true_aspect = qualidade_produto`. O pipeline calcula a divergência automaticamente.
2. **Sarcasmo e Gírias:** Frases como *"Parabéns pela agilidade, só demorou 2 meses rs"* devem receber `true_sentiment = negativo`, `true_aspect = entrega` e `is_sarcasm_or_slang = 1`.
3. **Múltiplos Aspectos:** Se houver entrega atrasada e produto ótimo (*"Produto excelente, mas atrasou 15 dias"*), escolha como `true_aspect` o tema que domina o sentimento principal ou que gera risco operacional, registrando o outro em `true_secondary_aspects`.
4. **Dupla Anotação (Recomendado):** Rotule um subconjunto de 50 avaliações com dois revisores (ou em duas sessões separadas) para medir o teto humano de Cohen's Kappa.
