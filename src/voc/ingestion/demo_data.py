"""Gerador de base realista PT-BR (espelhando Olist + Consumidor.gov.br) para validação e demo.

Inclui intencionalmente:
- Casos com PII brasileiro (nome, CPF, telefone, e-mail, CEP) para validar LGPD;
- Sarcasmo e gírias em português;
- Discordância nota vs. texto (ex.: nota 5 com texto negativo);
- Disparo temporal/regional realístico (+45% em atrasos de entrega no Nordeste nas 2 últimas semanas).
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

from voc.config import map_uf_to_region
from voc.ingestion.licenses import validate_dataset_license
from voc.schemas import CANONICAL_REVIEW_COLUMNS

_TEMPLATES: dict[tuple[str, str], list[str]] = {
    ("entrega", "negativo"): [
        "Meu pedido atrasou mais de 15 dias e os Correios não atualizam o rastreamento.",
        "Entrega péssima, prazo estourado e ainda não chegou na minha casa.",
        "Transportadora demorou demais, tive que esperar quase um mês pelo frete caro.",
        "Pedido extraviado na entrega, ninguém resolve o atraso no envio.",
        "Demorou horrores para chegar, prazo completamente desrespeitado.",
    ],
    ("entrega", "positivo"): [
        "Entrega super rápida, chegou antes do prazo combinado!",
        "Recebi tudo direitinho e muito rápido, parabéns à transportadora.",
        "Frete valeu a pena, chegou em 3 dias sem nenhum atraso.",
    ],
    ("qualidade_produto", "negativo"): [
        "Produto veio quebrado e com defeito logo no primeiro uso, qualidade péssima.",
        "Material muito frágil, diferente da foto do anúncio e cor errada.",
        "Não funciona direito, parece falsificado, dinheiro jogado fora.",
        "Veio danificado e faltando peça, qualidade horrível.",
    ],
    ("qualidade_produto", "positivo"): [
        "Produto excelente, acabamento perfeito e funciona super bem!",
        "Adorei a qualidade, superou minhas expectativas, recomendo muito.",
        "Ótimo material, exatamente como na foto e muito resistente.",
    ],
    ("embalagem", "negativo"): [
        "Caixa chegou toda amassada e rasgada, embalagem sem nenhuma proteção.",
        "Lacre da embalagem estava violado, faltou plástico-bolha na caixa.",
    ],
    ("embalagem", "positivo"): [
        "Muito bem embalado, caixa intacta com bastante proteção.",
    ],
    ("atendimento", "negativo"): [
        "Atendimento do SAC é um descaso, pedi devolução e reembolso e ninguém responde.",
        "Vendedor não responde contato para troca, suporte péssimo e difícil cancelar.",
        "Tive que pedir estorno porque a loja ignorou minhas mensagens no suporte.",
    ],
    ("atendimento", "positivo"): [
        "Atendimento excelente, o vendedor tirou todas as dúvidas rápido e educado.",
        "Suporte super atencioso, resolveram minha troca sem burocracia.",
    ],
    ("preco_cobranca", "negativo"): [
        "Achei o preço muito caro pelo que oferece e ainda teve cobrança errada na fatura.",
        "Nota fiscal veio com valor errado, péssimo custo-benefício.",
    ],
    ("preco_cobranca", "positivo"): [
        "Preço justo e ótimo custo-benefício, valeu muito o desconto!",
    ],
    ("outros", "neutro"): [
        "Recebi o pedido conforme esperado, nada a destacar.",
        "Compra normal, tudo ok dentro do padrão.",
    ],
}

_SARCASM_TEMPLATES: list[tuple[str, str, str]] = [
    (
        "entrega",
        "negativo",
        "Parabéns pela agilidade, só demorou 40 dias pra entregar, uma maravilha sqn kkkk.",
    ),
    (
        "qualidade_produto",
        "negativo",
        "Ótimo produto para jogar direto no lixo, que beleza de qualidade kkk.",
    ),
    (
        "atendimento",
        "negativo",
        "Nota 10 pra enrolação do SAC, adorei esperar duas semanas sem resposta, só que não.",
    ),
    (
        "entrega",
        "negativo",
        "Chegou super rápido... só que em outro século né, que piada essa transportadora.",
    ),
]

_PII_SNIPPETS: list[str] = [
    " Meu nome é Carlos Eduardo Silva, CPF 123.456.789-01, telefone (11) 98765-4321.",
    " Podem me ligar no (81) 99123-4567 ou mandar email para maria.souza@exemplo.com.br.",
    " Moro na Rua das Flores, 450, CEP 01310-100, pedido #99887766.",
    " Fale com João Pedro Oliveira pelo contato joao.pedro@mail.com.",
]

_CATEGORIES = [
    "cama_mesa_banho",
    "beleza_saude",
    "informatica_acessorios",
    "eletronicos",
    "moveis_decoracao",
    "relogios_presentes",
]

_STATES_BY_REGION = {
    "Sudeste": ["SP", "RJ", "MG", "ES"],
    "Sul": ["PR", "RS", "SC"],
    "Nordeste": ["BA", "PE", "CE", "RN", "PB", "MA"],
    "Centro-Oeste": ["DF", "GO", "MT", "MS"],
    "Norte": ["PA", "AM", "TO"],
}


def generate_demo_reviews(
    n_reviews: int = 2500,
    seed: int = 42,
    output_path: Path | None = None,
) -> pl.DataFrame:
    """Gera base sintética realista em PT-BR (estrutura Olist) com anomalias controladas."""
    license_meta = validate_dataset_license("olist", mode="portfolio")
    rng = random.Random(seed)

    start_date = datetime(2024, 1, 1)
    total_weeks = 16
    rows: list[dict] = []

    all_states = [uf for ufs in _STATES_BY_REGION.values() for uf in ufs]
    state_weights = [
        4.0 if uf in ("SP", "RJ", "MG") else (2.0 if uf in ("BA", "PE", "CE", "PR", "RS") else 1.0)
        for uf in all_states
    ]

    for i in range(n_reviews):
        week_idx = rng.randint(0, total_weeks - 1)
        created_at = start_date + timedelta(
            days=week_idx * 7 + rng.randint(0, 6),
            hours=rng.randint(8, 22),
            minutes=rng.randint(0, 59),
        )
        uf = rng.choices(all_states, weights=state_weights, k=1)[0]
        region = map_uf_to_region(uf)
        category = rng.choice(_CATEGORIES)

        # Injeta anomalia realista: nas 2 últimas semanas (semanas 14 e 15),
        # atrasos de entrega disparam fortemente no Nordeste
        is_nordeste_spike = region == "Nordeste" and week_idx >= total_weeks - 2 and rng.random() < 0.62

        is_sarcasm = False
        if is_nordeste_spike:
            aspect, sentiment = "entrega", "negativo"
            text = rng.choice(_TEMPLATES[(aspect, sentiment)])
            rating = rng.choices([1.0, 2.0, 3.0], weights=[0.65, 0.25, 0.10])[0]
        elif rng.random() < 0.055:
            aspect, sentiment, text = rng.choice(_SARCASM_TEMPLATES)
            is_sarcasm = True
            rating = rng.choices([1.0, 2.0, 5.0], weights=[0.55, 0.25, 0.20])[0]
        else:
            key = rng.choices(
                list(_TEMPLATES.keys()),
                weights=[0.20, 0.16, 0.16, 0.16, 0.06, 0.04, 0.08, 0.04, 0.04, 0.03, 0.03],
                k=1,
            )[0]
            aspect, sentiment = key
            text = rng.choice(_TEMPLATES[key])
            if sentiment == "positivo":
                rating = rng.choices([5.0, 4.0, 1.0], weights=[0.74, 0.22, 0.04])[0]
            elif sentiment == "negativo":
                # Injeta ~8% de discordância nota 5 com texto negativo (cenário citado no PDF)
                rating = rng.choices([1.0, 2.0, 3.0, 5.0], weights=[0.55, 0.25, 0.12, 0.08])[0]
            else:
                rating = 3.0

        # Injeta PII em ~7% dos textos para auditar o módulo LGPD
        if rng.random() < 0.07:
            text = text + rng.choice(_PII_SNIPPETS)

        rows.append(
            {
                "review_id": f"demo_olist_{i:06d}",
                "source": "olist",
                "license": f"{license_meta['license']} (demo sintético)",
                "created_at": created_at,
                "state": uf,
                "region": region,
                "category": category,
                "company": "Olist Marketplace",
                "rating": rating,
                "text_raw": text,
                "language": "pt-BR",
                "_true_aspect_hint": aspect,
                "_true_sentiment_hint": sentiment,
                "_is_sarcasm_hint": is_sarcasm,
            }
        )

    df = pl.DataFrame(rows)
    canonical = df.select(CANONICAL_REVIEW_COLUMNS)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        canonical.write_parquet(output_path)
        # Salva também ground-truth sintético auxiliar apenas para scripts de demo/teste
        df.write_parquet(output_path.with_name(output_path.stem + "_with_hints.parquet"))

    return canonical


def generate_demo_consumidor_gov(
    output_path: Path | None = None,
    seed: int = 42,
) -> pl.DataFrame:
    """Gera tabela setorial realista espelhando indicadores do Consumidor.gov.br."""
    validate_dataset_license("consumidor_gov", mode="portfolio")
    rng = random.Random(seed)

    segments = [
        ("Comércio Eletrônico", "Varejo Digital A"),
        ("Comércio Eletrônico", "Marketplace B"),
        ("Transporte e Logística", "Transportadora Nacional"),
        ("Serviços Financeiros", "Banco Digital C"),
    ]
    problem_map = [
        ("entrega", "Entrega / Demora na entrega"),
        ("qualidade_produto", "Produto com vício ou defeito"),
        ("atendimento", "Atendimento / SAC"),
        ("preco_cobranca", "Cobrança / Contestação"),
        ("embalagem", "Produto danificado no transporte"),
    ]
    regions = ["Sudeste", "Nordeste", "Sul", "Centro-Oeste", "Norte"]
    periods = ["2024-01", "2024-02", "2024-03", "2024-04"]

    rows: list[dict] = []
    for period in periods:
        for segment, company in segments:
            for region in regions:
                for aspect, problem_group in problem_map:
                    base = rng.randint(80, 420)
                    if region == "Nordeste" and aspect == "entrega" and period == "2024-04":
                        base = int(base * 1.48)
                    rows.append(
                        {
                            "period": period,
                            "segment": segment,
                            "company": company,
                            "region": region,
                            "mapped_aspect": aspect,
                            "problem_group": problem_group,
                            "total_tickets": base,
                            "resolved_rate": round(rng.uniform(0.62, 0.89), 4),
                            "avg_rating": round(rng.uniform(2.1, 4.1), 2),
                        }
                    )

    df = pl.DataFrame(rows)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(output_path)
    return df
