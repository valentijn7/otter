# %%
import argparse
import logging
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ThreadPoolExecutor,
    wait,
)
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import xarray as xr
import zarr
from hydra.utils import instantiate
from omegaconf import DictConfig
from tqdm import tqdm

from otter.data.datasets import GriddedWeatherTask
from otter.data.labelled_array import forecast_to_xarray
from otter.data.source.utils import VARIABLES_WITH_SCALING_FACTORS
from otter.evaluate.constants import HEADLINE_LEVELS, HEADLINE_VARIABLES
from otter.experiment.run_state import RunState
from otter.experiment.utils import load_experiment_config
from otter.models.architectures.transformer_blocks import TransformerBlock
from otter.models.forecasting_model import ForecastingModel

# %%
logging.basicConfig(level=logging.INFO)


def load_dependencies(
    experiment_name: str,
    overrides: list[str] | None = None,
    root_results: str = "_results",
    data_path: str | None = None,
):
    if overrides is None:
        overrides = []

    config = load_experiment_config(
        experiment_name,
        override_args=overrides,
        results_dir=root_results,
    )
    config.model.device = "cuda"
    # The saved paths are those of the machine that trained the run.
    config.info.experiment_path = f"{root_results}/{experiment_name}"
    if data_path is not None:
        config.data_source.path = data_path
    config.test_dataloader.dataset.load_targets = False

    experiment = instantiate(config)
    experiment_path = Path(experiment.info.experiment_path)

    dataloader = experiment.test_dataloader
    ds: GriddedWeatherTask = dataloader.dataset

    model: ForecastingModel = experiment.model.to("cuda")

    checkpoint_path = experiment_path / "checkpoints" / "latest.pt"
    run_state = RunState.load(checkpoint_path)
    model.load_state_dict(run_state.model_state)
    model.eval()
    if mc_dropout_ensemble_size(config) is not None:
        enable_mc_dropout(model)

    zarr_path = experiment_path / "forecasts.zarr"

    return (
        config,
        model,
        dataloader,
        ds,
        zarr_path,
    )


def mc_dropout_ensemble_size(config: DictConfig) -> int | None:
    """Size of the MC dropout ensemble a run was validated with, or None
    for a deterministic run.

    Runs fine-tuned with a CRPS loss on MC dropout ensembles only forecast
    well with dropout on: with it off, they drift.
    """
    validation = config.constants.get("validation", {})
    if not validation.get("mc_dropout", False):
        return None
    return int(validation.num_ensemble_members)


def enable_mc_dropout(model: torch.nn.Module) -> None:
    """Turn on dropout and drop-path, so that each forward pass samples an
    MC dropout ensemble member, as in the runs' validation."""
    for module in model.modules():
        if isinstance(module, (torch.nn.Dropout, TransformerBlock)):
            # Not .train(), which would also put submodules, such as
            # mixture-of-experts layers, in train mode.
            module.training = True


def headline_fields(variables_and_levels: list[str]) -> list[int]:
    """Indices of the headline variables, at every headline level."""
    fields = []
    for index, name in enumerate(variables_and_levels):
        variable, _, level = name.partition("/level_")
        if variable in HEADLINE_VARIABLES and (
            not level or int(level) in HEADLINE_LEVELS
        ):
            fields.append(index)
    return fields


def _resize_dimension(group: zarr.Group, dimension: str, size: int) -> None:
    """ resize only arrays whose xarray dimensions include the named axis """
    for name in group.array_keys():
        array = group[name]
        dimensions = list(array.attrs["_ARRAY_DIMENSIONS"])
        if dimension in dimensions:
            shape = list(array.shape)
            shape[dimensions.index(dimension)] = size
            array.resize(tuple(shape))


DEFAULT_CHUNK_TARGET_MIB = 64.0
# Chunk groups held in host memory at once: one filling, one being written.
BUFFERED_CHUNK_GROUPS = 2
_SINGLE_DIMENSIONS = ("time", "level")


def _chunk_layout(
    num_members: int | None,
    num_leads: int,
    unit_bytes: int,
    target_bytes: int,
) -> tuple[int, int]:
    """ member and lead chunk lengths for chunks of at most target_bytes

    A chunk holds one time, one level and the whole horizontal grid
    (unit_bytes). It also holds every lead of as many members as fit, or,
    if one member of all leads is too big, one member and as many leads as
    fit. Only a single horizontal field may exceed the target.
    """
    if target_bytes < 1:
        raise ValueError("The target chunk size must be positive")
    member_chunk = num_members or 1
    lead_chunk = num_leads
    if num_members is not None and (
        member_chunk * lead_chunk * unit_bytes > target_bytes
    ):
        member_chunk = max(
            1, min(num_members, target_bytes // (lead_chunk * unit_bytes))
        )
    if member_chunk * lead_chunk * unit_bytes > target_bytes:
        lead_chunk = max(
            1, min(num_leads, target_bytes // (member_chunk * unit_bytes))
        )
    return member_chunk, lead_chunk


@dataclass
class _StreamStore:
    """ an open streamed Zarr store and the chunk layout it was made with """

    group: Any
    member_chunk: int
    lead_chunk: int
    dims: dict[str, tuple[str, ...]]
    dtypes: dict[str, np.dtype[Any]]


@dataclass
class _ChunkGroup:
    """ the frames of one member/lead chunk, held until it is complete """

    member_start: int
    lead_start: int
    buffers: dict[str, npt.NDArray[Any]]
    expected: int
    placed: int = 0
    inserts: list[Future[Any]] = field(default_factory=list)
    writes: list[Future[Any]] = field(default_factory=list)


def _create_stream_store(
    zarr_path: Path,
    step: xr.Dataset,
    selected_leads: list[int],
    num_members: int | None,
    chunk_target_bytes: int,
) -> _StreamStore:
    """ create the store, with its final shape and chunks, from one step """
    unit_bytes = (
        step.sizes["latitude"]
        * step.sizes["longitude"]
        * max(array.dtype.itemsize for array in step.data_vars.values())
    )
    member_chunk, lead_chunk = _chunk_layout(
        num_members, len(selected_leads), unit_bytes, chunk_target_bytes
    )
    # The coordinates are one chunk, not one file per value.
    encoding: dict[str, dict[str, Any]] = {
        "time": {
            "units": "hours since 2020-01-01T00:00:00",
            "dtype": "int64",
        },
        "prediction_timedelta": {
            "units": "hours",
            "dtype": "int64",
            "chunks": [len(selected_leads)],
        },
    }
    if num_members is not None:
        encoding["realization"] = {"chunks": [num_members]}
    for name, variable in step.data_vars.items():
        sizes = {
            "realization": member_chunk,
            "prediction_timedelta": lead_chunk,
        }
        encoding[str(name)] = {
            "chunks": [
                1 if dim in _SINGLE_DIMENSIONS else sizes.get(dim, size)
                for dim, size in variable.sizes.items()
            ]
        }
    # Defer consolidation: stale metadata otherwise hides later resizes.
    step.to_zarr(
        zarr_path, mode="w", encoding=encoding,
        zarr_format=2, consolidated=False,
    )
    group = zarr.open_group(str(zarr_path), mode="a", use_consolidated=False)

    # Resize each array once: separate resizes of lead and realization
    # can restore the other's old size through cached array metadata.
    for name in group.array_keys():
        array = group[name]
        dimensions = list(array.attrs["_ARRAY_DIMENSIONS"])
        shape = list(array.shape)
        if "prediction_timedelta" in dimensions:
            shape[dimensions.index("prediction_timedelta")] = len(
                selected_leads
            )
        if num_members is not None and "realization" in dimensions:
            shape[dimensions.index("realization")] = num_members
        if tuple(shape) != array.shape:
            array.resize(tuple(shape))

    # The CF encodings above store timedelta coordinates in hours.
    group["prediction_timedelta"][:] = selected_leads
    if num_members is not None:
        group["realization"][:] = np.arange(num_members)
    return _StreamStore(
        group=group,
        member_chunk=member_chunk,
        lead_chunk=lead_chunk,
        dims={
            str(name): tuple(
                group[str(name)].attrs["_ARRAY_DIMENSIONS"]
            )
            for name in step.data_vars
        },
        dtypes={str(name): v.dtype for name, v in step.data_vars.items()},
    )


def _write_chunk_group(
    store: _StreamStore,
    chunk_group: _ChunkGroup,
    name: str,
    time_offset: int,
) -> None:
    """ write one variable of a complete chunk group, then free its buffer """
    buffer = chunk_group.buffers.pop(name)
    region = []
    for dimension, size in zip(store.dims[name], buffer.shape, strict=True):
        if dimension == "time":
            region.append(slice(time_offset, time_offset + size))
        elif dimension == "realization":
            start = chunk_group.member_start
            region.append(slice(start, start + size))
        elif dimension == "prediction_timedelta":
            start = chunk_group.lead_start
            region.append(slice(start, start + size))
        else:
            region.append(slice(None))
    # The region covers whole chunks, so no chunk is read back or rewritten.
    store.group[name][tuple(region)] = buffer


def _raise_finished(futures: set[Future[Any]]) -> set[Future[Any]]:
    """ raise the errors of finished futures, and return the others """
    for future in futures:
        if future.done():
            future.result()
    return {future for future in futures if not future.done()}


def _stream_batch_to_zarr(
    model: ForecastingModel,
    batch: Any,
    zero_times: npt.NDArray[Any],
    zarr_path: Path,
    selected_leads: list[int],
    fields: list[int],
    variables_and_levels: list[str],
    temporal_resolution_hours: int,
    lats: npt.NDArray[Any],
    lons: npt.NDArray[Any],
    num_members: int | None,
    time_offset: int,
    store: _StreamStore | None,
    write_workers: int = 0,
    chunk_target_bytes: int = int(DEFAULT_CHUNK_TARGET_MIB * 1024**2),
) -> _StreamStore:
    """ stream each selected lead of each member into chunk-sized buffers

    A lead/member frame is copied into the buffer of its Zarr chunk, and a
    chunk is written once, when its last frame has arrived. This writes a
    few large chunk files, not one small file per lead and member. At most
    BUFFERED_CHUNK_GROUPS chunk groups are held on the host at a time, so
    memory is bounded by the chunk target times the number of fields,
    independent of horizon and members.

    With write_workers > 0, that many threads convert frames and write
    chunks while the model computes the next lead.
    """
    positions = {lead: index for index, lead in enumerate(selected_leads)}
    members = num_members or 1

    def convert(
        frame: npt.NDArray[Any], lead: int, member: int | None
    ) -> xr.Dataset:
        """ convert one lead/member to physical units """
        step = forecast_to_xarray(
            forecast=frame[..., None, :],
            zero_times=zero_times,
            temporal_resolution_hours=temporal_resolution_hours,
            variables_and_levels=variables_and_levels,
            lats=lats,
            lons=lons,
            lead_time_hours=[lead],
        )
        if member is not None:
            step = step.expand_dims(realization=[member])
        for variable, factor in VARIABLES_WITH_SCALING_FACTORS.items():
            if variable in step:
                step[variable] = step[variable] / factor
        return step

    def place(
        step: xr.Dataset,
        chunk_group: _ChunkGroup,
        member: int | None,
        lead: int,
    ) -> None:
        """ copy one converted lead/member into its chunk buffers """
        assert store is not None
        for name, variable in step.data_vars.items():
            dims = store.dims[str(name)]
            region = []
            for dimension in dims:
                if dimension == "realization":
                    assert member is not None
                    local = member - chunk_group.member_start
                    region.append(slice(local, local + 1))
                elif dimension == "prediction_timedelta":
                    local = positions[lead] - chunk_group.lead_start
                    region.append(slice(local, local + 1))
                else:
                    region.append(slice(None))
            chunk_group.buffers[str(name)][tuple(region)] = (
                variable.transpose(*dims).values
            )

    def convert_and_place(
        frame: npt.NDArray[Any],
        chunk_group: _ChunkGroup,
        member: int | None,
        lead: int,
    ) -> None:
        place(convert(frame, lead, member), chunk_group, member, lead)

    pool = ThreadPoolExecutor(write_workers) if write_workers else None
    pending: set[Future[Any]] = set()
    open_groups: dict[tuple[int, int], _ChunkGroup] = {}
    flushing: list[_ChunkGroup] = []
    written = 0

    def reap_flushed() -> None:
        for chunk_group in list(flushing):
            if all(future.done() for future in chunk_group.writes):
                for future in chunk_group.writes:
                    future.result()
                flushing.remove(chunk_group)

    def group_for(member: int, position: int) -> _ChunkGroup:
        """ the chunk group of a frame, allocating its buffers on first use """
        assert store is not None
        member_start = member // store.member_chunk * store.member_chunk
        lead_start = position // store.lead_chunk * store.lead_chunk
        key = (member_start, lead_start)
        if key in open_groups:
            return open_groups[key]
        # Bound host memory: wait for the oldest chunks to reach the disk.
        while flushing and (
            len(open_groups) + len(flushing) >= BUFFERED_CHUNK_GROUPS
        ):
            wait(flushing[0].writes)
            reap_flushed()
        member_count = min(store.member_chunk, members - member_start)
        lead_count = min(store.lead_chunk, len(selected_leads) - lead_start)
        buffers = {}
        for name, dims in store.dims.items():
            shape = list(store.group[name].shape)
            for index, dimension in enumerate(dims):
                if dimension == "time":
                    shape[index] = len(zero_times)
                elif dimension == "realization":
                    shape[index] = member_count
                elif dimension == "prediction_timedelta":
                    shape[index] = lead_count
            buffers[name] = np.empty(shape, dtype=store.dtypes[name])
        open_groups[key] = _ChunkGroup(
            member_start, lead_start, buffers, member_count * lead_count
        )
        return open_groups[key]

    def complete(chunk_group: _ChunkGroup) -> None:
        """ write a chunk group that has received all of its frames """
        nonlocal written
        for future in chunk_group.inserts:
            future.result()
        chunk_group.inserts.clear()
        del open_groups[(chunk_group.member_start, chunk_group.lead_start)]
        written += 1
        assert store is not None
        names = list(chunk_group.buffers)
        if pool is None:
            for name in names:
                _write_chunk_group(store, chunk_group, name, time_offset)
        else:
            chunk_group.writes = [
                pool.submit(
                    _write_chunk_group, store, chunk_group, name, time_offset
                )
                for name in names
            ]
            flushing.append(chunk_group)

    try:
        for member in range(members):
            index = member if num_members is not None else None
            seen = set()
            with (
                torch.no_grad(),
                torch.amp.autocast("cuda", dtype=torch.float16),
            ):
                for lead, mean in model.iter_forecast_means(batch):
                    if lead not in positions:
                        continue
                    frame = mean[..., fields].detach().cpu().numpy()
                    first = store is None
                    if first:
                        # The first frame creates the store, so it runs alone.
                        step = convert(frame, lead, index)
                        store = _create_stream_store(
                            zarr_path, step, selected_leads, num_members,
                            chunk_target_bytes,
                        )
                    chunk_group = group_for(member, positions[lead])
                    if first:
                        place(step, chunk_group, index, lead)
                    elif pool is None:
                        convert_and_place(frame, chunk_group, index, lead)
                    else:
                        # Bound host memory to one waiting frame per worker.
                        while len(pending) >= write_workers:
                            wait(pending, return_when=FIRST_COMPLETED)
                            pending = _raise_finished(pending)
                        future = pool.submit(
                            convert_and_place, frame, chunk_group, index, lead
                        )
                        pending.add(future)
                        chunk_group.inserts.append(future)
                    chunk_group.placed += 1
                    if chunk_group.placed == chunk_group.expected:
                        complete(chunk_group)
                    seen.add(lead)
                    del frame
            if seen != set(selected_leads):
                raise ValueError("Missing selected leads in streamed forecast")
        if open_groups:
            raise RuntimeError("Streamed forecast left chunks incomplete")
        # Finish this batch: the next one resizes the time axis.
        for future in pending:
            future.result()
        for chunk_group in flushing:
            for future in chunk_group.writes:
                future.result()
        assert store is not None
        expected = -(-members // store.member_chunk) * -(
            -len(selected_leads) // store.lead_chunk
        )
        if written != expected:
            raise RuntimeError(
                f"Wrote {written} of {expected} chunk groups"
            )
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    assert store is not None
    return store


def _append_streamed_times(
    group: Any,
    zero_times: npt.NDArray[Any],
    time_offset: int,
) -> None:
    """ extend the existing Zarr store for another initialization batch """
    count = len(zero_times)
    _resize_dimension(group, "time", time_offset + count)
    offset_hours = (
        zero_times.astype("datetime64[ns]")
        - np.datetime64("2020-01-01T00:00:00", "ns")
    ) / np.timedelta64(1, "h")
    if not np.all(offset_hours == np.floor(offset_hours)):
        raise ValueError("Forecast init time is not aligned to the hour")
    group["time"][time_offset:time_offset + count] = offset_hours.astype(int)


def generate_forecasts(
    experiment_name: str,
    model: ForecastingModel,
    dataloader: torch.utils.data.DataLoader,
    ds: GriddedWeatherTask,
    zarr_path: Path,
    headline_only: bool = False,
    lead_frequency_hours: int | None = None,
    num_ensemble_members: int | None = None,
    stream_to_zarr: bool = False,
    write_workers: int = 0,
    chunk_target_mib: float | None = None,
):
    """Forecast from each init in the dataloader, and save to zarr.

    With num_ensemble_members set, the model is run that many times per
    init, and the members are saved along a "realization" dimension. The
    model should then sample, e.g. with enable_mc_dropout.

    stream_to_zarr writes one selected lead/member at a time to Zarr.
    It bounds GPU and CPU output memory independent of horizon and members.
    Training and the default inference path remain unchanged.

    write_workers > 0 converts and writes streamed leads in that many
    threads, overlapping the host work with the model and with each other.
    The saved forecast is identical; 0 writes on the main thread.

    With stream_to_zarr, the forecast is saved in chunks of about
    chunk_target_mib MiB (uncompressed; default DEFAULT_CHUNK_TARGET_MIB),
    each holding one time, one level, the whole grid, and as many leads and
    members as fit. Each chunk is held in memory until it is complete, so
    host memory is bounded by about BUFFERED_CHUNK_GROUPS times
    chunk_target_mib times the number of fields saved. The values do not
    depend on the chunk size.
    """
    if write_workers < 0:
        raise ValueError("write_workers must be zero or positive")
    if write_workers and not stream_to_zarr:
        raise ValueError("write_workers requires stream_to_zarr")
    if chunk_target_mib is not None:
        if not stream_to_zarr:
            raise ValueError("chunk_target_mib requires stream_to_zarr")
        if chunk_target_mib <= 0:
            raise ValueError("chunk_target_mib must be positive")
    chunk_target_bytes = int(
        (chunk_target_mib or DEFAULT_CHUNK_TARGET_MIB) * 1024**2
    )
    lats = ds.dataset.get_coord_by_name("latitude").values
    lons = ds.dataset.get_coord_by_name("longitude").values

    temporal_resolution_hours = int(
        ds.temporal_resolution / np.timedelta64(1, "h")
    )
    fields = list(range(len(ds.trg_variables_and_levels)))
    if headline_only:
        fields = headline_fields(ds.trg_variables_and_levels)
    variables_and_levels = [ds.trg_variables_and_levels[i] for i in fields]

    all_lead_time_hours = [
        int(lead / np.timedelta64(1, "h")) for lead in ds.target_timedeltas
    ]
    leads = [
        index
        for index, hours in enumerate(all_lead_time_hours)
        if lead_frequency_hours is None or hours % lead_frequency_hours == 0
    ]
    lead_time_hours = [all_lead_time_hours[i] for i in leads]

    if not lead_time_hours:
        raise ValueError("No selected forecast lead times")
    if stream_to_zarr and zarr_path.exists():
        raise FileExistsError(zarr_path)
    store = None
    time_offset = 0

    # Loop through the dataloader and save to Zarr
    for batch_idx, batch in tqdm(enumerate(dataloader)):
        zero_times = batch.zero_time
        print(f"Generating forecast with zero_time {zero_times}")
        batch = batch.to("cuda")
        if stream_to_zarr:
            if batch_idx:
                _append_streamed_times(store.group, zero_times, time_offset)
            store = _stream_batch_to_zarr(
                model, batch, zero_times, zarr_path, lead_time_hours,
                fields, variables_and_levels, temporal_resolution_hours,
                lats, lons, num_ensemble_members, time_offset, store,
                write_workers, chunk_target_bytes,
            )
            time_offset += len(zero_times)
            continue
        members = []
        for _ in range(num_ensemble_members or 1):
            with (
                torch.no_grad(),
                torch.amp.autocast("cuda", dtype=torch.float16),
            ):
                prd_dist, _ = model(
                    batch=batch, grad_ckpt_start_timestep=9999
                )
                prediction = prd_dist.mean[:, :, :, leads][..., fields]
                forecast = prediction.cpu().numpy()
            members.append(
                forecast_to_xarray(
                    forecast=forecast,
                    zero_times=zero_times,
                    temporal_resolution_hours=temporal_resolution_hours,
                    variables_and_levels=variables_and_levels,
                    lats=lats,
                    lons=lons,
                    lead_time_hours=lead_time_hours,
                )
            )

        if num_ensemble_members is None:
            (ds_batch,) = members
        else:
            # The dimension name WeatherBench2 expects for ensembles.
            ds_batch = xr.concat(members, dim="realization")
            ds_batch = ds_batch.assign_coords(
                realization=np.arange(num_ensemble_members)
            )

        for variable, scaling_factor in VARIABLES_WITH_SCALING_FACTORS.items():
            if variable in ds_batch:
                # Undo the scaling for some variables to adjust units.
                # This scaling doesn't apply to the zarr dataset directly, so we
                # need to reverse it here.
                ds_batch[variable] = ds_batch[variable] / scaling_factor

        if batch_idx == 0:
            # Initialize the zarr store on disk
            encoding: dict[str, dict[str, Any]] = {
                "time": {
                    "units": "hours since 2020-01-01T00:00:00",
                    "dtype": "int64",
                }
            }
            # One chunk per field per forecast, rather than many small
            # chunks, which are slow to write to blob storage.
            for name, field in ds_batch.data_vars.items():
                chunks = [
                    1 if dim in ("time", "level", "realization") else size
                    for dim, size in field.sizes.items()
                ]
                encoding[str(name)] = {"chunks": chunks}
            ds_batch.to_zarr(
                zarr_path, mode="w", encoding=encoding, zarr_format=2
            )
        else:
            # Append to the existing zarr store along the 'time' dimension
            ds_batch.to_zarr(zarr_path, append_dim="time", zarr_format=2)

    if stream_to_zarr and store is not None:
        # Every chunk group was written (checked per batch), so no chunk
        # reads back as missing. Resizing metadata is consolidated after
        # the final write.
        zarr.consolidate_metadata(str(zarr_path))


# %%
if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_name", type=str)
    parser.add_argument(
        "--overrides",
        nargs="+",
        help="Hydra config overrides",
        default=None,
    )
    parser.add_argument(
        "--root_results",
        default="_results",
        help="Directory holding the experiment. Forecasts are saved in it.",
    )
    parser.add_argument(
        "--data_path",
        default=None,
        help="Overrides data_source.path from the experiment config.",
    )
    parser.add_argument(
        "--headline_only",
        action="store_true",
        help="Save only the variables and levels of the headline scores.",
    )
    parser.add_argument(
        "--lead_frequency_hours",
        type=int,
        default=None,
        help="Save only lead times that are multiples of this.",
    )
    parser.add_argument(
        "--stream_to_zarr", action="store_true",
        help="Write each forecast lead/member to Zarr immediately.",
    )
    args = parser.parse_args()

    experiment_name = args.experiment_name

    (
        config,
        model,
        dataloader,
        ds,
        zarr_path,
    ) = load_dependencies(
        experiment_name,
        overrides=args.overrides,
        root_results=args.root_results,
        data_path=args.data_path,
    )

    if not zarr_path.exists():
        logging.info(f"Generating forecasts for {experiment_name}...")
        generate_forecasts(
            experiment_name=experiment_name,
            model=model,
            dataloader=dataloader,
            ds=ds,
            zarr_path=zarr_path,
            headline_only=args.headline_only,
            lead_frequency_hours=args.lead_frequency_hours,
            num_ensemble_members=mc_dropout_ensemble_size(config),
            stream_to_zarr=args.stream_to_zarr,
        )
    else:
        logging.info(
            f"Forecast already exists at {zarr_path}, skipping generation."
        )
