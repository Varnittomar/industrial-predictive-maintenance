
import pandas as pd

from generate_data import main


def test_dataset_is_generated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    main()

    file_path = tmp_path / "data" / "machine_sensor_data.csv"

    assert file_path.exists()


def test_dataset_has_expected_columns(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    main()

    df = pd.read_csv("data/machine_sensor_data.csv")

    expected_columns = {
        "machine_id",
        "machine_type",
        "air_temperature_k",
        "process_temperature_k",
        "rotational_speed_rpm",
        "torque_nm",
        "tool_wear_min",
        "failure",
    }

    assert expected_columns.issubset(set(df.columns))


def test_dataset_contains_5000_records(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    main()

    df = pd.read_csv("data/machine_sensor_data.csv")

    assert len(df) == 5000


def test_failure_labels_are_binary(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    main()

    df = pd.read_csv("data/machine_sensor_data.csv")

    assert set(df["failure"].unique()).issubset({0, 1})
