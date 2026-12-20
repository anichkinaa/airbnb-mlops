import mlflow

from src.tracking import setup_mlflow, train_and_log


def test_train_and_log_records_run(splits, tmp_path):
    X_train, X_test, y_train, y_test = splits
    setup_mlflow(tmp_path, experiment="test-exp")
    run_id, pipe, metrics = train_and_log("tiny", X_train, X_test, y_train, y_test, max_iter=10)

    run = mlflow.get_run(run_id)
    assert run.data.params["max_iter"] == "10"
    assert set(run.data.metrics) == {"test_MAE", "test_RMSE", "test_R2"}
    loaded = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
    assert len(loaded.predict(X_test)) == len(X_test)
