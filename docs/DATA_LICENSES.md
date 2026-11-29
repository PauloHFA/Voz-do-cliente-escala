# Governança de Licenças de Dados — Voz do Cliente em Escala

Este documento registra a origem, a licença e as restrições de uso de todas as fontes de dados utilizadas no pipeline **Voz do Cliente em Escala**.

## Princípio Fundamental: Pipeline Comercial vs. Bases de Demonstração

- **O produto comercializável é o código e o pipeline** (ingestão, anonimização LGPD, modelagem híbrida, causa-raiz, avaliação, painel e alertas).
- Em ambiente produtivo/comercial, **os dados pertencem exclusivamente ao cliente** (tickets de SAC, respostas de NPS e avaliações obtidas por APIs oficiais com credenciais do próprio cliente).
- **É proibido** realizar raspagem (*scraping*) de avaliações de terceiros em plataformas que vedam essa prática (ex.: Reclame Aqui, Mercado Livre, Google Play/App Store de apps de terceiros).

## Matriz de Licenças

| Dataset | Origem | Licença | Uso em Portfólio / Testes | Uso em Produto Comercial | Observações e Cuidados |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Olist (Brazilian E-Commerce)** | Kaggle (`olistbr/brazilian-ecommerce`) | **CC BY-NC-SA 4.0** | Sim | **Não** | Uso estritamente não comercial e *share-alike*. Contém texto livre em PT-BR; obrigatório rodar o módulo LGPD/PII antes de LLM ou publicação. |
| **Consumidor.gov.br** | Senacon / MJSP (`dados.gov.br`) | **CC BY 4.0** | Sim | Sim (com atribuição) | Base já anonimizada com campos estruturados (empresa, segmento, problema, nota, resolução). Validar sempre o dicionário de dados da remessa baixada. |
| **Amazon Reviews 2023** | McAuley Lab (UCSD) | Termos do projeto | Sim (teste de volume) | **Não sem revisão** | Utilizado exclusivamente como recorte de benchmark para comprovar vazão e memória em escala. |
| **B2W-Reviews01** *(opcional)* | Corpus acadêmico PT-BR | Verificar licença vigente | Condicional | **Não** | Utilizar somente versão anonimizada conforme requisitos da LGPD. |
| **Dados do Cliente** | SAC / NPS / API oficial | Proprietária (contrato/DPA) | Não | **Sim** | Único insumo permitido para entrega comercial. Exige remoção de PII antes de envio a provedores externos de LLM. |

## Enforcement Técnico no Pipeline

O arquivo [data_licenses.yaml](file:///c:/Projetos/Voz%20do%20cliente%20em%20escala/configs/data_licenses.yaml) é validado automaticamente na ingestão:
- Quando o pipeline roda em modo `production`, qualquer tentativa de ingerir uma fonte marcada com `commercial_use_allowed: false` (como Olist ou Amazon 2023) gera erro bloqueante (`LicenseComplianceError`).
- Quando roda em modo `portfolio` ou `benchmark`, a fonte é registrada com sua licença nos metadados de saída para rastreabilidade completa no painel.
