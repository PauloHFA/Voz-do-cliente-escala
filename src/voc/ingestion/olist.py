"""Conector de ingestão para a base Olist (Kaggle — CC BY-NC-SA 4.0)."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from voc.config import map_uf_to_region
from voc.ingestion.licenses import validate_dataset_license
from voc.schemas import CANONICAL_REVIEW_COLUMNS, ExecutionMode


def ingest_olist(
    raw_dir: Path,
    output_path: Path | None = None,
    mode: ExecutionMode = "portfolio",
    only_with_text: bool = False,
) -> pl.DataFrame:
    """Lê os CSVs do Olist e produz um DataFrame no schema canônico.

    Suporta o conjunto completo do Kaggle (reviews + orders + customers + items + products)
    ou apenas `olist_order_reviews_dataset.csv` isolado.
    """
    license_meta = validate_dataset_license("olist", mode=mode)
    reviews_file = raw_dir / "olist_order_reviews_dataset.csv"
    if not reviews_file.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {reviews_file}. "
            "Baixe o dataset Olist no Kaggle (olistbr/brazilian-ecommerce) "
            "e salve os CSVs em data/raw/olist/."
        )

    reviews = pl.read_csv(
        reviews_file,
        infer_schema_length=10000,
        ignore_errors=True,
    )

    # Concatena título + mensagem quando disponíveis
    title_col = (
        pl.col("review_comment_title").cast(pl.Utf8).fill_null("")
        if "review_comment_title" in reviews.columns
        else pl.lit("")
    )
    msg_col = (
        pl.col("review_comment_message").cast(pl.Utf8).fill_null("")
        if "review_comment_message" in reviews.columns
        else pl.lit("")
    )

    df = reviews.with_columns(
        pl.when((title_col != "") & (msg_col != ""))
        .then(pl.concat_str([title_col, msg_col], separator=". "))
        .when(msg_col != "")
        .then(msg_col)
        .otherwise(title_col)
        .str.strip_chars()
        .alias("text_raw"),
        pl.col("review_score").cast(pl.Float64, strict=False).alias("rating"),
        pl.col("review_creation_date")
        .cast(pl.Utf8)
        .str.to_datetime(strict=False)
        .alias("created_at"),
    )

    # Enriquecimento opcional com UF/Região via orders + customers
    orders_file = raw_dir / "olist_orders_dataset.csv"
    customers_file = raw_dir / "olist_customers_dataset.csv"
    if orders_file.exists() and customers_file.exists() and "order_id" in df.columns:
        orders = pl.read_csv(orders_file, columns=["order_id", "customer_id"])
        customers = pl.read_csv(customers_file, columns=["customer_id", "customer_state"])
        geo = orders.join(customers, on="customer_id", how="left").select(
            ["order_id", "customer_state"]
        )
        df = df.join(geo, on="order_id", how="left").rename({"customer_state": "state"})
    else:
        df = df.with_columns(pl.lit("NA").alias("state"))

    # Enriquecimento opcional com categoria de produto via order_items + products
    items_file = raw_dir / "olist_order_items_dataset.csv"
    products_file = raw_dir / "olist_products_dataset.csv"
    if items_file.exists() and products_file.exists() and "order_id" in df.columns:
        items = (
            pl.read_csv(items_file, columns=["order_id", "product_id"])
            .unique(subset=["order_id"], keep="first")
        )
        products = pl.read_csv(
            products_file, columns=["product_id", "product_category_name"]
        )
        cat = items.join(products, on="product_id", how="left").select(
            ["order_id", "product_category_name"]
        )
        df = df.join(cat, on="order_id", how="left").rename(
            {"product_category_name": "category"}
        )
    else:
        df = df.with_columns(pl.lit("geral").alias("category"))

    df = df.with_columns(
        pl.col("review_id").cast(pl.Utf8).alias("review_id"),
        pl.lit("olist").alias("source"),
        pl.lit(license_meta["license"]).alias("license"),
        pl.col("state").cast(pl.Utf8).fill_null("NA"),
        pl.col("category").cast(pl.Utf8).fill_null("geral"),
        pl.lit("Olist Marketplace").alias("company"),
        pl.lit("pt-BR").alias("language"),
    ).with_columns(
        pl.col("state").map_elements(map_uf_to_region, return_dtype=pl.Utf8).alias("region")
    )

    if only_with_text:
        df = df.filter(pl.col("text_raw").str.len_chars() > 0)

    df = df.unique(subset=["review_id"], keep="first").select(CANONICAL_REVIEW_COLUMNS)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(output_path)

    return df
