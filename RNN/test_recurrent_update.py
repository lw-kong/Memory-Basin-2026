from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from artifacts import load_checkpoint, save_run_artifacts
from config import TrainConfig, config_to_dict
from model import (
    AdditiveLowRankUpdate,
    TrainableBiasScale,
    TrainableWeightScale,
    VanillaRNN,
    bias_scale_diagnostics,
    configure_frozen_bias_scales,
    configure_frozen_weight_scales,
    configure_input_and_inter_layer_updates,
    configure_recurrent_bias_training,
    configure_recurrent_updates,
    inter_layer_update_diagnostics,
    recurrent_update_diagnostics,
    weight_scale_diagnostics,
)
from train import train_rnn


class RecurrentUpdateTests(unittest.TestCase):
    def test_initial_effective_weight_equals_base_exactly(self) -> None:
        model = VanillaRNN(hidden_size=12, num_layers=2)
        initial = [cell.weight_hh.detach().clone() for cell in model.cells]

        configure_recurrent_updates(model, rank=3, alpha=3.0)

        for cell, expected in zip(model.cells, initial):
            self.assertTrue(torch.equal(cell.weight_hh.detach(), expected))
            self.assertFalse(cell.parametrizations.weight_hh.original.requires_grad)

    def test_factor_gradients_and_update_rank(self) -> None:
        model = VanillaRNN(hidden_size=10)
        configure_recurrent_updates(model, rank=2, alpha=2.0)
        cell = model.cells[0]
        update = cell.parametrizations.weight_hh[0]
        self.assertIsInstance(update, AdditiveLowRankUpdate)
        optimizer = torch.optim.SGD([update.A, update.B], lr=0.1)

        cell.weight_hh.square().sum().backward()
        self.assertIsNone(cell.parametrizations.weight_hh.original.grad)
        self.assertIsNotNone(update.A.grad)
        self.assertIsNotNone(update.B.grad)
        self.assertTrue(torch.count_nonzero(update.A.grad).item() == 0)
        self.assertGreater(torch.count_nonzero(update.B.grad).item(), 0)
        optimizer.step()
        optimizer.zero_grad()

        cell.weight_hh.square().sum().backward()
        self.assertGreater(torch.count_nonzero(update.A.grad).item(), 0)
        diagnostics = recurrent_update_diagnostics(model)
        self.assertEqual(len(diagnostics), 1)
        self.assertLessEqual(diagnostics[0]["numerical_rank"], 2)

    def test_rank_zero_only_freezes_recurrent_weight(self) -> None:
        model = VanillaRNN(hidden_size=8)
        configure_recurrent_updates(model, rank=0)
        self.assertFalse(model.cells[0].weight_hh.requires_grad)
        self.assertTrue(model.cells[0].weight_ih.requires_grad)
        self.assertTrue(next(model.readout.parameters()).requires_grad)

    def test_input_weight_freeze_and_inter_layer_low_rank_updates(self) -> None:
        model = VanillaRNN(hidden_size=10, num_layers=3)
        initial_inter_weights = [
            cell.weight_ih.detach().clone() for cell in model.cells[1:]
        ]

        configure_input_and_inter_layer_updates(
            model,
            train_input_weight=False,
            rank=2,
            alpha=4.0,
        )

        self.assertFalse(model.cells[0].weight_ih.requires_grad)
        self.assertFalse(hasattr(model.cells[0], "parametrizations"))
        for cell, initial in zip(model.cells[1:], initial_inter_weights):
            self.assertTrue(torch.equal(cell.weight_ih.detach(), initial))
            self.assertFalse(cell.parametrizations.weight_ih.original.requires_grad)
            self.assertEqual(cell.parametrizations.weight_ih[0].rank, 2)
        diagnostics = inter_layer_update_diagnostics(model)
        self.assertEqual(len(diagnostics), 2)
        self.assertTrue(all(item["numerical_rank"] <= 2 for item in diagnostics))

    def test_extreme_freeze_mode_only_trains_readout(self) -> None:
        model = VanillaRNN(hidden_size=512, num_layers=2)
        configure_recurrent_updates(model, rank=0)
        configure_input_and_inter_layer_updates(
            model,
            train_input_weight=False,
            rank=0,
        )
        configure_recurrent_bias_training(model, train_recurrent_bias=False)

        trainable = {
            name: parameter
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }

        self.assertTrue(all(name.startswith("readout.") for name in trainable))
        self.assertEqual(sum(parameter.numel() for parameter in trainable.values()), 264_195)

        frozen_weights = [
            model.cells[0].weight_ih.detach().clone(),
            *(cell.weight_hh.detach().clone() for cell in model.cells),
            model.cells[1].weight_ih.detach().clone(),
        ]
        configure_frozen_weight_scales(
            model,
            train_input_weight_scale=True,
            train_recurrent_weight_scales=True,
            train_inter_layer_weight_scales=True,
        )
        scaled_weights = [
            model.cells[0].weight_ih.detach(),
            *(cell.weight_hh.detach() for cell in model.cells),
            model.cells[1].weight_ih.detach(),
        ]
        self.assertTrue(
            all(torch.equal(actual, expected) for actual, expected in zip(scaled_weights, frozen_weights))
        )
        trainable = {
            name: parameter
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        self.assertEqual(sum(parameter.numel() for parameter in trainable.values()), 264_199)
        self.assertEqual(
            sum(name.endswith("log_scale") for name in trainable),
            4,
        )

        model.cells[0].weight_ih.square().sum().backward()
        input_scale = model.cells[0].parametrizations.weight_ih[0]
        self.assertIsInstance(input_scale, TrainableWeightScale)
        self.assertIsNotNone(input_scale.log_scale.grad)
        self.assertIsNone(model.cells[0].parametrizations.weight_ih.original.grad)

    def test_rnn_bias_is_random_not_zero(self) -> None:
        torch.manual_seed(0)
        model = VanillaRNN(hidden_size=64, num_layers=2)
        bound = 1.0 / (64**0.5)
        for cell in model.cells:
            for bias in (cell.bias_ih, cell.bias_hh):
                self.assertFalse(torch.equal(bias, torch.zeros_like(bias)))
                self.assertTrue(float(bias.abs().max()) <= bound + 1e-6)

    def test_rnn_weight_sparsity_masks_cell_weights_only(self) -> None:
        torch.manual_seed(1)
        sparse = VanillaRNN(hidden_size=64, num_layers=2, weight_sparsity=0.9)

        for cell in sparse.cells:
            zero_frac_hh = float((cell.weight_hh == 0).float().mean())
            self.assertGreater(zero_frac_hh, 0.8)
            self.assertLess(zero_frac_hh, 0.98)
            # Input / inter-layer weights stay dense.
            self.assertGreater(float((cell.weight_ih != 0).float().mean()), 0.9)

        # Biases and readout stay dense under the sparsity knob.
        for cell in sparse.cells:
            self.assertGreater(float((cell.bias_ih != 0).float().mean()), 0.9)
        for module in sparse.readout:
            if isinstance(module, torch.nn.Linear):
                self.assertGreater(float((module.weight != 0).float().mean()), 0.9)

        # Default sparsity=0 is deterministic for a fixed seed.
        torch.manual_seed(2)
        a = VanillaRNN(hidden_size=32, weight_sparsity=0.0)
        torch.manual_seed(2)
        b = VanillaRNN(hidden_size=32, weight_sparsity=0.0)
        self.assertTrue(torch.equal(a.cells[0].weight_hh, b.cells[0].weight_hh))

    def test_rnn_weight_sparsity_restores_pre_sparsity_spectral_radius(self) -> None:
        from model import matrix_spectral_radius

        torch.manual_seed(4)
        dense = VanillaRNN(hidden_size=48, weight_sparsity=0.0)
        rho_dense = matrix_spectral_radius(dense.cells[0].weight_hh)

        torch.manual_seed(4)
        sparse = VanillaRNN(hidden_size=48, weight_sparsity=0.85)
        rho_sparse = matrix_spectral_radius(sparse.cells[0].weight_hh)
        self.assertAlmostEqual(rho_sparse, rho_dense, places=4)
        self.assertGreater(float((sparse.cells[0].weight_hh == 0).float().mean()), 0.7)
        # weight_ih untouched relative to the dense same-seed init.
        self.assertTrue(torch.equal(dense.cells[0].weight_ih, sparse.cells[0].weight_ih))

    def test_recurrent_init_spectral_radius_target(self) -> None:
        from model import matrix_spectral_radius

        torch.manual_seed(5)
        model = VanillaRNN(
            hidden_size=40,
            weight_sparsity=0.8,
            recurrent_init_spectral_radius=0.95,
        )
        rho = matrix_spectral_radius(model.cells[0].weight_hh)
        self.assertAlmostEqual(rho, 0.95, places=4)

        torch.manual_seed(6)
        dense_scaled = VanillaRNN(
            hidden_size=40,
            weight_sparsity=0.0,
            recurrent_init_spectral_radius=1.2,
        )
        self.assertAlmostEqual(
            matrix_spectral_radius(dense_scaled.cells[0].weight_hh),
            1.2,
            places=4,
        )

    def test_bias_scales_freeze_vectors_and_train_gains(self) -> None:
        model = VanillaRNN(hidden_size=16, num_layers=2)
        configure_recurrent_bias_training(model, train_recurrent_bias=False)
        initial = [
            (cell.bias_ih.detach().clone(), cell.bias_hh.detach().clone())
            for cell in model.cells
        ]
        configure_frozen_bias_scales(model, train_recurrent_bias_scales=True)

        for cell, (bias_ih0, bias_hh0) in zip(model.cells, initial):
            self.assertTrue(torch.equal(cell.bias_ih.detach(), bias_ih0))
            self.assertTrue(torch.equal(cell.bias_hh.detach(), bias_hh0))
            self.assertIsInstance(cell.parametrizations.bias_ih[0], TrainableBiasScale)
            self.assertIsInstance(cell.parametrizations.bias_hh[0], TrainableBiasScale)
            self.assertFalse(cell.parametrizations.bias_ih.original.requires_grad)
            self.assertFalse(cell.parametrizations.bias_hh.original.requires_grad)

        diagnostics = bias_scale_diagnostics(model)
        self.assertEqual(len(diagnostics), 4)
        self.assertTrue(all(abs(item["scale"] - 1.0) < 1e-6 for item in diagnostics))

        model.cells[0].bias_ih.square().sum().backward()
        scale = model.cells[0].parametrizations.bias_ih[0]
        self.assertIsNotNone(scale.log_scale.grad)
        self.assertIsNone(model.cells[0].parametrizations.bias_ih.original.grad)

    def test_bias_scales_restore_and_report_diagnostics(self) -> None:
        source = VanillaRNN(hidden_size=8, num_layers=2)
        configure_recurrent_updates(source, rank=0)
        configure_input_and_inter_layer_updates(
            source,
            train_input_weight=False,
            rank=0,
        )
        configure_recurrent_bias_training(source, train_recurrent_bias=False)
        configure_frozen_bias_scales(source, True)
        with torch.no_grad():
            for item in bias_scale_diagnostics(source):
                cell = source.cells[item["layer"]]
                parametrization = getattr(
                    cell.parametrizations,
                    item["parameter_name"],
                )[0]
                parametrization.log_scale.fill_(0.3)

        config = TrainConfig(
            attractor_ids=["limit_cycle"],
            data_offset=2,
            train_steps=12,
            warm_steps=2,
            val_steps=2,
            reference_steps=4,
            hidden_size=8,
            num_layers=2,
            recurrent_update_rank=0,
            train_input_weight=False,
            inter_layer_update_rank=0,
            train_recurrent_bias=False,
            train_recurrent_bias_scales=True,
            bptt_len=3,
            batch_size=2,
            epochs=0,
            device="cpu",
            seed=321,
        )
        restored, _, result = train_rnn(
            config,
            return_result=True,
            initial_state_dict=source.state_dict(),
        )
        self.assertEqual(len(result["bias_scale_diagnostics"]), 4)
        self.assertTrue(
            all(
                abs(item["log_scale"] - 0.3) < 1e-6
                for item in result["bias_scale_diagnostics"]
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            save_run_artifacts(run_dir, restored, result)
            loaded = load_checkpoint(run_dir / "checkpoint_best.pt")["model"]
            loaded_diagnostics = bias_scale_diagnostics(loaded)
            self.assertEqual(len(loaded_diagnostics), 4)
            self.assertTrue((run_dir / "bias_scale_diagnostics.json").exists())

    def test_weight_scales_restore_and_report_diagnostics(self) -> None:
        source = VanillaRNN(hidden_size=8, num_layers=2)
        configure_recurrent_updates(source, rank=0)
        configure_input_and_inter_layer_updates(
            source,
            train_input_weight=False,
            rank=0,
        )
        configure_recurrent_bias_training(source, train_recurrent_bias=False)
        configure_frozen_weight_scales(source, True, True, True)
        with torch.no_grad():
            for item in weight_scale_diagnostics(source):
                cell = source.cells[item["layer"]]
                parametrization = getattr(
                    cell.parametrizations,
                    item["parameter_name"],
                )[0]
                parametrization.log_scale.fill_(0.2)

        config = TrainConfig(
            attractor_ids=["limit_cycle"],
            data_offset=2,
            train_steps=12,
            warm_steps=2,
            val_steps=2,
            reference_steps=4,
            hidden_size=8,
            num_layers=2,
            recurrent_update_rank=0,
            train_input_weight=False,
            inter_layer_update_rank=0,
            train_recurrent_bias=False,
            train_input_weight_scale=True,
            train_recurrent_weight_scales=True,
            train_inter_layer_weight_scales=True,
            bptt_len=3,
            batch_size=2,
            epochs=0,
            device="cpu",
            seed=654,
        )

        restored, _, result = train_rnn(
            config,
            return_result=True,
            initial_state_dict=source.state_dict(),
        )

        self.assertEqual(len(result["weight_scale_diagnostics"]), 4)
        self.assertTrue(
            all(
                abs(item["log_scale"] - 0.2) < 1e-6
                for item in result["weight_scale_diagnostics"]
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            save_run_artifacts(run_dir, restored, result)
            loaded = load_checkpoint(run_dir / "checkpoint_best.pt")["model"]
            loaded_diagnostics = weight_scale_diagnostics(loaded)
            self.assertEqual(len(loaded_diagnostics), 4)
            self.assertTrue((run_dir / "weight_scale_diagnostics.json").exists())

    def test_parametrized_checkpoint_round_trip(self) -> None:
        model = VanillaRNN(hidden_size=8)
        configure_recurrent_updates(model, rank=2, alpha=4.0)
        with torch.no_grad():
            model.cells[0].parametrizations.weight_hh[0].B.normal_()
        alpha_keys = [key for key in model.state_dict() if key.endswith(".alpha")]
        self.assertEqual(len(alpha_keys), 1)
        self.assertEqual(float(model.state_dict()[alpha_keys[0]]), 4.0)
        config = TrainConfig(
            hidden_size=8,
            recurrent_update_rank=2,
            recurrent_update_alpha=4.0,
            device="cpu",
        )
        payload = {
            "model_state_dict": model.state_dict(),
            "model_kwargs": {
                "input_dim": 3,
                "hidden_size": 8,
                "num_layers": 1,
                "readout_hidden": None,
                "leak_rate": 1.0,
            },
            "config": config_to_dict(config),
            "reference_trajectories": None,
            "history": [],
        }

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            torch.save(payload, path)
            restored = load_checkpoint(path)["model"]

        self.assertTrue(
            torch.equal(
                restored.cells[0].weight_hh.detach(),
                model.cells[0].weight_hh.detach(),
            )
        )
        self.assertFalse(restored.cells[0].parametrizations.weight_hh.original.requires_grad)

    def test_checkpoint_rejects_alpha_mismatch_and_loads_legacy_state(self) -> None:
        model = VanillaRNN(hidden_size=8)
        configure_recurrent_updates(model, rank=2, alpha=4.0)
        state = model.state_dict()
        model_kwargs = {
            "input_dim": 3,
            "hidden_size": 8,
            "num_layers": 1,
            "readout_hidden": None,
            "leak_rate": 1.0,
        }
        with tempfile.TemporaryDirectory() as directory:
            mismatch_path = Path(directory) / "mismatch.pt"
            torch.save(
                {
                    "model_state_dict": state,
                    "model_kwargs": model_kwargs,
                    "config": config_to_dict(
                        TrainConfig(
                            hidden_size=8,
                            recurrent_update_rank=2,
                            recurrent_update_alpha=8.0,
                        )
                    ),
                },
                mismatch_path,
            )
            with self.assertRaisesRegex(ValueError, "alpha"):
                load_checkpoint(mismatch_path)

            legacy_path = Path(directory) / "legacy.pt"
            legacy_state = type(state)(
                (key, value) for key, value in state.items() if not key.endswith(".alpha")
            )
            torch.save(
                {
                    "model_state_dict": legacy_state,
                    "model_kwargs": model_kwargs,
                    "config": config_to_dict(
                        TrainConfig(
                            hidden_size=8,
                            recurrent_update_rank=2,
                            recurrent_update_alpha=4.0,
                        )
                    ),
                },
                legacy_path,
            )
            restored = load_checkpoint(legacy_path)["model"]

        self.assertEqual(
            float(restored.cells[0].parametrizations.weight_hh[0].alpha),
            4.0,
        )

    def test_plain_state_dict_is_loaded_before_parametrization(self) -> None:
        source = VanillaRNN(hidden_size=8)
        source_recurrent_weight = source.cells[0].weight_hh.detach().clone()
        config = TrainConfig(
            attractor_ids=["limit_cycle"],
            data_offset=2,
            train_steps=12,
            warm_steps=2,
            val_steps=2,
            reference_steps=4,
            hidden_size=8,
            recurrent_update_rank=2,
            bptt_len=3,
            batch_size=2,
            epochs=0,
            device="cpu",
            seed=321,
        )

        restored, _ = train_rnn(config, initial_state_dict=source.state_dict())

        self.assertTrue(
            torch.equal(
                restored.cells[0].parametrizations.weight_hh.original.detach(),
                source_recurrent_weight,
            )
        )
        self.assertTrue(torch.equal(restored.cells[0].weight_hh.detach(), source_recurrent_weight))

    def test_parametrized_state_dict_is_restored_for_training(self) -> None:
        source = VanillaRNN(hidden_size=8)
        configure_recurrent_updates(source, rank=2, alpha=4.0)
        with torch.no_grad():
            source.cells[0].parametrizations.weight_hh[0].B.normal_()
        expected = source.cells[0].weight_hh.detach().clone()
        config = TrainConfig(
            attractor_ids=["limit_cycle"],
            data_offset=2,
            train_steps=12,
            warm_steps=2,
            val_steps=2,
            reference_steps=4,
            hidden_size=8,
            recurrent_update_rank=2,
            recurrent_update_alpha=4.0,
            bptt_len=3,
            batch_size=2,
            epochs=0,
            device="cpu",
            seed=456,
        )

        restored, _ = train_rnn(config, initial_state_dict=source.state_dict())

        self.assertTrue(torch.equal(restored.cells[0].weight_hh.detach(), expected))
        self.assertFalse(restored.cells[0].parametrizations.weight_hh.original.requires_grad)
        config.recurrent_update_alpha = 8.0
        with self.assertRaisesRegex(ValueError, "alpha"):
            train_rnn(config, initial_state_dict=source.state_dict())

    def test_training_and_validation_interfaces_with_low_rank_update(self) -> None:
        config = TrainConfig(
            attractor_ids=["limit_cycle"],
            preset="K3",
            data_offset=2,
            train_steps=20,
            warm_steps=3,
            val_steps=4,
            reference_steps=8,
            hidden_size=8,
            num_layers=2,
            recurrent_update_rank=2,
            recurrent_update_alpha=None,
            train_input_weight=False,
            train_recurrent_bias=False,
            inter_layer_update_rank=2,
            inter_layer_update_alpha=4.0,
            bptt_len=4,
            batch_size=2,
            chunk_stride=4,
            epochs=1,
            patience=0,
            device="cpu",
            seed=123,
        )

        model, metric, result = train_rnn(config, return_result=True)

        self.assertIsInstance(model, VanillaRNN)
        self.assertTrue(np.isfinite(metric))
        self.assertEqual(len(result["history"]), 1)
        self.assertEqual(result["validation"]["per_attractor"][0]["predict"].shape, (4, 3))
        self.assertEqual(len(result["recurrent_update_diagnostics"]), 2)
        self.assertTrue(
            all(item["rank_limit"] == 2 for item in result["recurrent_update_diagnostics"])
        )
        self.assertEqual(len(result["inter_layer_update_diagnostics"]), 1)
        self.assertEqual(result["inter_layer_update_diagnostics"][0]["rank_limit"], 2)
        self.assertFalse(model.cells[0].weight_ih.requires_grad)
        self.assertFalse(model.cells[0].bias_ih.requires_grad)
        self.assertFalse(model.cells[1].bias_hh.requires_grad)

        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            save_run_artifacts(run_dir, model, result)
            self.assertTrue((run_dir / "recurrent_update_diagnostics.json").exists())
            self.assertTrue((run_dir / "recurrent_update_diagnostics.npz").exists())
            self.assertTrue((run_dir / "inter_layer_update_diagnostics.json").exists())
            self.assertTrue((run_dir / "inter_layer_update_diagnostics.npz").exists())
            restored = load_checkpoint(run_dir / "checkpoint_best.pt")["model"]
            self.assertFalse(restored.cells[0].weight_ih.requires_grad)
            self.assertFalse(restored.cells[0].bias_ih.requires_grad)
            self.assertFalse(restored.cells[1].bias_hh.requires_grad)
            self.assertEqual(restored.cells[1].parametrizations.weight_ih[0].rank, 2)
            self.assertEqual(
                float(restored.cells[1].parametrizations.weight_ih[0].alpha),
                4.0,
            )


if __name__ == "__main__":
    unittest.main()
