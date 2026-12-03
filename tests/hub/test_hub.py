"""Checks that experiments export to the Hub layout and load back."""

from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr
from hydra.utils import instantiate
from omegaconf import OmegaConf
from safetensors import safe_open

from otter.data.utils import ZarrDatasource
from otter.experiment.run_state import RunState
from otter.experiment.utils import (
    _get_config,
    _write_config,
    load_experiment_config,
)
from otter.hub import (
    CONFIG_FILE,
    LICENSE_FILE,
    MODEL_CARD_FILE,
    WEATHERBENCH2_ERA5,
    WEIGHTS_FILE,
    ZARR_DATASOURCE,
    _config_for_init,
    export_experiment,
    forecast,
    forecast_overrides,
    load_pretrained,
)

EXPERIMENT_NAME = "2026-01-01_00-00-test-otter"
INIT_TIME = "2020-07-01T00:00:00"


def _write_experiment(results_dir: Path) -> torch.nn.Module:
    """Write a small experiment as training does, returning its model."""
    config = _get_config(
        "otter.experiment.config",
        "base",
        [
            # Reduce model size to keep test fast and prevent OOMs.
            "model.backbone_network.token_dimensions=[16,16,16]",
            "model.backbone_network.num_heads=2",
            "model.backbone_network.num_blocks_per_stage=[1,1]",
            "model.backbone_network.num_bottom_blocks=1",
        ],
    )
    run_dir = results_dir / EXPERIMENT_NAME
    run_dir.mkdir(parents=True)
    _write_config(config, str(run_dir), repo=None)

    config.model.device = "cpu"
    model = instantiate(config.model)
    RunState(
        model_state=model.state_dict(),
        optimizer_state={},
        scheduler_state={},
        scaler_state={},
        rollout_horizon_scheduler_state={},
        epoch=1,
        step=7,
    ).save(run_dir / "checkpoints" / "latest.pt")
    return model


def test_export_and_load_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results_dir = tmp_path / "_results"
    model = _write_experiment(results_dir)

    output_dir = export_experiment(
        EXPERIMENT_NAME,
        tmp_path / "export",
        root_results=results_dir,
        repo_id="org/otter-test",
    )

    assert sorted(path.name for path in output_dir.iterdir()) == sorted(
        [CONFIG_FILE, LICENSE_FILE, MODEL_CARD_FILE, WEIGHTS_FILE]
    )
    config = OmegaConf.load(output_dir / CONFIG_FILE)
    assert OmegaConf.to_container(config.data_source) == {
        "_target_": ZARR_DATASOURCE,
        "path": WEATHERBENCH2_ERA5[(121, 240)],
    }
    assert "org/otter-test" in (output_dir / MODEL_CARD_FILE).read_text()
    with safe_open(output_dir / WEIGHTS_FILE, "pt") as weights:
        metadata = weights.metadata()
    assert metadata["experiment_name"] == EXPERIMENT_NAME
    assert metadata["step"] == "7"

    # Away from the repo root, as for a user of the Hub model.
    monkeypatch.chdir(tmp_path)
    loaded, _ = load_pretrained(output_dir, device="cpu")

    assert not loaded.training
    expected = model.state_dict()
    actual = loaded.state_dict()
    assert actual.keys() == expected.keys()
    for name, tensor in expected.items():
        assert torch.equal(actual[name], tensor), name
    assert actual["backbone_network.freq_cis"].is_complex()


def test_forecast_overrides_select_one_init(tmp_path: Path) -> None:
    results_dir = tmp_path / "_results"
    _write_experiment(results_dir)
    # The datasource only needs the coordinates to build the task.
    data_path = tmp_path / "era5.zarr"
    times = np.arange(
        np.datetime64("2020-06-30T00"),
        np.datetime64("2020-07-03T00"),
        np.timedelta64(6, "h"),
    )
    xr.Dataset(
        {"2m_temperature": (("time",), np.zeros(len(times)))},
        coords={
            "time": times,
            "latitude": [-90.0, 0.0, 90.0],
            "longitude": [0.0, 180.0],
        },
    ).to_zarr(data_path, consolidated=True, zarr_format=2)

    config = load_experiment_config(
        EXPERIMENT_NAME,
        forecast_overrides(
            INIT_TIME, data_path=str(data_path), lead_time_hours=48
        ),
        results_dir=results_dir,
    )
    task = instantiate(config.test_dataloader).dataset

    assert isinstance(task.dataset, ZarrDatasource)
    assert len(task) == 1
    assert task.get_zero_times() == [np.datetime64(INIT_TIME)]
    assert len(task.target_timedeltas) == 48 // 6
    assert not task.load_targets


def _fake_forecast_run(monkeypatch: pytest.MonkeyPatch) -> dict[str, list]:
    """ replace model loading and forecasting, recording what happens """
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from otter import hub

    record: dict[str, list] = {"loaded": [], "seeds": [], "generated": []}
    config = OmegaConf.create(
        {
            "test_dataloader": {
                "dataset": {
                    "start_date_zero_time": "2020-07-01T00",
                    "end_date_zero_time": "2020-07-01T00",
                }
            }
        }
    )

    def load_pretrained(*args, **kwargs):
        record["loaded"].append(kwargs["overrides"])
        return MagicMock(), config

    def fake_instantiate(dataloader):
        init = dataloader.dataset.start_date_zero_time
        assert dataloader.dataset.end_date_zero_time == init
        return SimpleNamespace(dataset=SimpleNamespace(init=init))

    def generate_forecasts(**kwargs):
        record["generated"].append(
            (kwargs["dataloader"].dataset.init, kwargs["zarr_path"])
        )

    monkeypatch.setattr(hub, "load_pretrained", load_pretrained)
    monkeypatch.setattr(hub, "mc_dropout_ensemble_size", lambda config: None)
    monkeypatch.setattr(hub, "instantiate", fake_instantiate)
    monkeypatch.setattr(hub, "generate_forecasts", generate_forecasts)
    monkeypatch.setattr(hub.torch, "manual_seed", record["seeds"].append)
    return record


def test_forecast_loads_the_model_once_for_several_inits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ forecast each init into its own store, seeded the same way """
    record = _fake_forecast_run(monkeypatch)
    inits = ["2020-07-01T00", "2020-07-02T00", "2020-07-03T00"]
    outputs = [tmp_path / f"{index}.zarr" for index in range(3)]

    forecast("repo", inits, outputs, seed=7)

    assert len(record["loaded"]) == 1
    assert record["seeds"] == [7, 7, 7]
    assert record["generated"] == list(zip(inits, outputs))


def test_forecast_with_one_init_still_takes_strings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _fake_forecast_run(monkeypatch)
    forecast("repo", "2020-07-01T00", str(tmp_path / "a.zarr"))
    assert record["generated"] == [("2020-07-01T00", tmp_path / "a.zarr")]


@pytest.mark.parametrize(
    ("inits", "outputs", "end", "message"),
    [
        (["a", "b"], ["x.zarr"], None, "one output path"),
        (["a", "b"], ["x.zarr", "x.zarr"], None, "output paths must differ"),
        (["a", "b"], ["x.zarr", "y.zarr"], "c", "single init time"),
    ],
)
def test_forecast_rejects_inconsistent_inits_before_loading(
    monkeypatch: pytest.MonkeyPatch, inits: list[str], outputs: list[str],
    end: str | None, message: str,
) -> None:
    record = _fake_forecast_run(monkeypatch)
    with pytest.raises(ValueError, match=message):
        forecast("repo", inits, outputs, end_init_time=end)
    assert not record["loaded"]


def test_streamed_forecast_refuses_existing_output_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _fake_forecast_run(monkeypatch)
    (tmp_path / "b.zarr").mkdir()
    with pytest.raises(FileExistsError):
        forecast(
            "repo", ["a", "b"], [tmp_path / "a.zarr", tmp_path / "b.zarr"],
            stream_to_zarr=True,
        )
    assert not record["loaded"]


def test_config_for_init_moves_only_the_dates() -> None:
    config = OmegaConf.create(
        {
            "model": {"layers": 2},
            "test_dataloader": {
                "dataset": {
                    "start_date_zero_time": "2020-07-01T00",
                    "end_date_zero_time": "2020-07-05T00",
                }
            },
        }
    )
    moved = _config_for_init(config, "2020-07-09T06")
    assert moved.test_dataloader.dataset.start_date_zero_time == (
        "2020-07-09T06"
    )
    assert moved.test_dataloader.dataset.end_date_zero_time == "2020-07-09T06"
    assert moved.model == config.model
    assert config.test_dataloader.dataset.end_date_zero_time == (
        "2020-07-05T00"
    )


def test_warm_up_forecast_is_run_first_and_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ run the first init once more before the real forecasts """
    from otter import hub

    record = _fake_forecast_run(monkeypatch)
    seen = []

    def generate_forecasts(**kwargs):
        kwargs["zarr_path"].mkdir()
        seen.append((kwargs["dataloader"].dataset.init, kwargs["zarr_path"]))

    monkeypatch.setattr(hub, "generate_forecasts", generate_forecasts)
    inits = ["2020-07-01T00", "2020-07-02T00"]
    outputs = [tmp_path / "a.zarr", tmp_path / "b.zarr"]

    forecast("repo", inits, outputs, warm_up=True)

    warm = tmp_path / "a.zarr.warmup"
    assert seen == [
        ("2020-07-01T00", warm),
        ("2020-07-01T00", outputs[0]),
        ("2020-07-02T00", outputs[1]),
    ]
    assert not warm.exists()
    assert outputs[0].exists() and outputs[1].exists()
    assert len(record["loaded"]) == 1
    assert record["seeds"] == [0, 0, 0]
