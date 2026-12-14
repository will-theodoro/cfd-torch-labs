"""Tests for cross-platform Kaggle downloader, OpenFOAM ASCII I/O, and TorchScript/JSON export."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.data.download_kaggle_dataset import (
    download_dataset,
    resolve_kaggle_credentials,
    safe_extract_zip,
    write_dataset_manifest,
)
from scripts.data.download_kaggle_dataset import (
    main as download_main,
)
from scripts.openfoam.export_tbnn_openfoam import export_tbnn_checkpoint
from scripts.openfoam.predict_openfoam_case import predict_openfoam_time_dir
from src.data.turbulence_dataset import generate_synthetic_square_duct_case
from src.io.openfoam import (
    has_rust_kernels,
    load_openfoam_time_directory,
    read_openfoam_internal_field,
    write_openfoam_scalar_field,
    write_openfoam_symm_tensor_field,
)
from src.pipelines.tbnn_config import tbnn_config_from_dict
from src.pipelines.tbnn_runner import train_tbnn


def test_kaggle_downloader_catalog_credentials_and_zip_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    download_main(["--list"])
    out = capsys.readouterr().out
    assert "mcconkey-turbulence" in out

    # Test env var credentials
    monkeypatch.setenv("KAGGLE_USERNAME", "testuser")
    monkeypatch.setenv("KAGGLE_KEY", "secret123")
    assert resolve_kaggle_credentials() == ("testuser", "secret123")

    # Test file credentials fallback
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    cfg_dir = tmp_path / "kaggle_cfg"
    cfg_dir.mkdir()
    (cfg_dir / "kaggle.json").write_text(
        json.dumps({"username": "fileuser", "key": "filekey"}), encoding="utf-8"
    )
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(cfg_dir))
    assert resolve_kaggle_credentials() == ("fileuser", "filekey")

    # Dry run creates no network calls
    dry_dir = tmp_path / "dry"
    download_dataset("ryleymcconkey/ml-turbulence-dataset", dry_dir, dry_run=True)

    # Safe zip extraction + zip-slip rejection
    ok_zip = tmp_path / "ok.zip"
    with zipfile.ZipFile(ok_zip, "w") as zf:
        zf.writestr("sub/hello.txt", "cfd")
    extract_dir = tmp_path / "extracted"
    extract_dir.mkdir()
    assert safe_extract_zip(ok_zip, extract_dir) == 1
    assert (extract_dir / "sub" / "hello.txt").read_text(encoding="utf-8") == "cfd"

    manifest = write_dataset_manifest("owner/ds", extract_dir)
    assert json.loads(manifest.read_text(encoding="utf-8"))["file_count"] == 1

    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../../escape.txt", "bad")
    with pytest.raises(ValueError, match="Unsafe path"):
        safe_extract_zip(bad_zip, extract_dir)


def test_openfoam_ascii_field_roundtrip_and_time_dir(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=(10, 3, 3))
    b_sym = 0.5 * (a + np.swapaxes(a, -1, -2))
    nut = rng.uniform(1e-4, 1e-2, size=(10,))

    b_path = write_openfoam_symm_tensor_field(b_sym, tmp_path / "1000" / "b_tbnn")
    nut_path = write_openfoam_scalar_field(nut, tmp_path / "1000" / "nut_tbnn")

    b_read = read_openfoam_internal_field(b_path)
    nut_read = read_openfoam_internal_field(nut_path)
    assert np.allclose(b_read, b_sym, atol=1e-6)
    assert np.allclose(nut_read, nut, atol=1e-6)

    # Build a minimal OpenFOAM ASCII time directory with transposed gradU, k, omega, uniform gradp
    tdir = tmp_path / "case" / "500"
    tdir.mkdir(parents=True)
    grad_pope = rng.normal(size=(6, 3, 3))
    grad_of = np.swapaxes(grad_pope, -1, -2)

    tensor_lines = [
        "/* OpenFOAM gradU */\n",
        "internalField nonuniform List<tensor>\n6\n(\n",
    ]
    for m in grad_of:
        vals = " ".join(f"{v:.8e}" for v in m.ravel())
        tensor_lines.append(f"({vals})\n")
    tensor_lines.append(")\n;\n")
    (tdir / "gradU").write_text("".join(tensor_lines), encoding="utf-8")

    write_openfoam_scalar_field(np.full(6, 0.05), tdir / "k", object_name="k")
    write_openfoam_scalar_field(np.full(6, 10.0), tdir / "omega", object_name="omega")
    (tdir / "gradp").write_text(
        "// pressure gradient\ninternalField uniform (-0.01 0.0 0.0);\n",
        encoding="utf-8",
    )

    loaded = load_openfoam_time_directory(tdir, transpose_grad_u=True)
    assert np.allclose(loaded["grad_u"], grad_pope, atol=1e-6)
    assert np.allclose(loaded["epsilon"], 0.09 * 0.05 * 10.0, atol=1e-6)
    assert loaded["grad_p"].shape == (6, 3)


@pytest.mark.parametrize(
    "invariant_set,model_name",
    [("pope5", "residual_tbnn"), ("wu47", "ensemble_tbnn")],
)
def test_export_tbnn_openfoam_torchscript_and_json_parity(
    tmp_path: Path,
    invariant_set: str,
    model_name: str,
) -> None:
    cfg = tbnn_config_from_dict(
        {
            "experiment_name": f"export_{model_name}",
            "seed": 42,
            "dataset": {
                "source": "synthetic_duct",
                "train_reynolds": [1800.0, 3500.0],
                "val_reynolds": [2500.0],
                "test_reynolds": [2000.0],
                "synthetic_grid_size": 12,
            },
            "features": {
                "scaling": "wu2018",
                "invariant_set": invariant_set,
                "invariant_norm": "signed_log",
                "max_norm": None,
            },
            "model": {
                "name": model_name,
                "hidden_dim": 16,
                "num_blocks": 2,
                "ensemble_size": 2,
                "activation": "silu",
            },
            "training": {
                "epochs": 2,
                "batch_size": 64,
                "run_aposteriori_solver": False,
                "log_every": 2,
            },
        }
    )

    run_dir = tmp_path / f"run_{model_name}"
    train_tbnn(cfg, device_str="cpu", run_dir=run_dir, skip_eval=True)

    ts_path, json_path = export_tbnn_checkpoint(
        run_dir / "checkpoints" / "best.pt",
        expect_openfoam_grad=True,
    )
    assert ts_path.exists()
    assert json_path.exists()

    json_meta = json.loads(json_path.read_text(encoding="utf-8"))
    assert json_meta["schema_version"] == "1.1"
    assert json_meta["model_name"] == model_name
    assert json_meta["invariant_set"] == invariant_set
    assert json_meta["expect_openfoam_grad"] is True
    assert "min_log_var" in json_meta and "max_log_var" in json_meta
    assert isinstance(has_rust_kernels(), bool)

    # Reload TorchScript model with zero Python model class dependency and run inference
    ts_module = torch.jit.load(str(ts_path))
    case = generate_synthetic_square_duct_case(2000.0, grid_size=12, seed=0)
    grad_of = torch.tensor(np.swapaxes(case.grad_u[:16], -1, -2), dtype=torch.float32)
    k_t = torch.tensor(case.k[:16], dtype=torch.float32)
    eps_t = torch.tensor(case.epsilon[:16], dtype=torch.float32)

    if invariant_set == "pope5":
        b_tot, b_lin, b_nonlin = ts_module(grad_of, k_t, eps_t)
    else:
        assert case.grad_p is not None and case.grad_k is not None and case.u_mean is not None
        gp_t = torch.tensor(case.grad_p[:16], dtype=torch.float32)
        gk_t = torch.tensor(case.grad_k[:16], dtype=torch.float32)
        u_t = torch.tensor(case.u_mean[:16], dtype=torch.float32)
        b_tot, b_lin, b_nonlin = ts_module(grad_of, k_t, eps_t, gp_t, gk_t, u_t)

    assert b_tot.shape == (16, 3, 3)
    assert b_lin.shape == (16, 3, 3)
    assert b_nonlin.shape == (16, 3, 3)
    assert torch.isfinite(b_tot).all()

    # Also test end-to-end OpenFOAM ASCII time directory inference CLI (pope5)
    if invariant_set == "pope5":
        tdir = tmp_path / "of_case" / "1000"
        tdir.mkdir(parents=True)
        tensor_lines = ["internalField nonuniform List<tensor>\n16\n(\n"]
        for m in grad_of.numpy():
            tensor_lines.append("(" + " ".join(f"{v:.8e}" for v in m.ravel()) + ")\n")
        tensor_lines.append(")\n;\n")
        (tdir / "gradU").write_text("".join(tensor_lines), encoding="utf-8")
        write_openfoam_scalar_field(case.k[:16], tdir / "k", object_name="k")
        write_openfoam_scalar_field(case.epsilon[:16], tdir / "epsilon", object_name="epsilon")

        res = predict_openfoam_time_dir(
            run_dir / "checkpoints" / "best.pt",
            time_dir=tdir,
            device_str="cpu",
        )
        assert res["n_cells"] == 16
        assert res["final_realizability_violation_rate"] == 0.0
        b_written = read_openfoam_internal_field(tdir / "b_tbnn")
        r_written = read_openfoam_internal_field(tdir / "R_tbnn")
        nut_written = read_openfoam_internal_field(tdir / "nut_tbnn")
        assert b_written.shape == (16, 3, 3)
        assert r_written.shape == (16, 3, 3)
        assert nut_written.shape == (16,)
        assert np.all(nut_written >= 0.0)
