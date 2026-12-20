import io
from unittest.mock import MagicMock, patch

from src.config import Settings
from src.data import FEATURES, PRICE_MAX, PRICE_MIN, TARGET, load_from_s3, prepare, split


def test_load_from_s3_uses_boto3_without_network(raw_df):
    body = io.BytesIO(raw_df.to_csv(index=False).encode())
    fake_client = MagicMock()
    fake_client.get_object.return_value = {"Body": body}
    cfg = Settings(s3_bucket="test-bucket", s3_key="prepared/listings.csv")

    with patch("src.data.boto3.client", return_value=fake_client) as client:
        df = load_from_s3(cfg)

    client.assert_called_once()
    assert client.call_args.kwargs["endpoint_url"] == cfg.s3_endpoint_url
    fake_client.get_object.assert_called_once_with(Bucket="test-bucket", Key="prepared/listings.csv")
    assert df.shape == raw_df.shape
    assert list(df.columns) == list(raw_df.columns)


def test_prepare_filters_and_selects_columns(raw_df):
    df = prepare(raw_df)
    assert list(df.columns) == ["listing_id"] + FEATURES + [TARGET]
    assert df[TARGET].notna().all()
    assert df[TARGET].between(PRICE_MIN, PRICE_MAX).all()
    assert df["minimum_nights"].max() <= 365
    assert len(df) == len(raw_df) - 5  # пять строк с плохой ценой в фикстуре


def test_split_has_no_listing_leak(raw_df):
    df = prepare(raw_df)
    X_train, X_test, y_train, y_test = split(df, test_size=0.25)
    assert len(X_train) + len(X_test) == len(df)
    assert len(X_train) == len(y_train) and len(X_test) == len(y_test)
    assert list(X_train.columns) == FEATURES
    train_ids = set(df.loc[X_train.index, "listing_id"])
    test_ids = set(df.loc[X_test.index, "listing_id"])
    assert train_ids.isdisjoint(test_ids)
