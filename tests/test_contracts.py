import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch import nn

from groundcover.blur import KERNELS, RGB_FILTERS, blur_targets
from groundcover.data import crop_origin
from groundcover.layout import FIELDS, read_pairs
from groundcover.predict import predict_image
from groundcover.scoring import boundaries, confusion, objective, scores, semantic_boundary_loss
from groundcover.submission import COLUMNS, encode, export
from groundcover.train import fit


class DataContracts(unittest.TestCase):
    def test_fortran_rle_and_template_order(self):
        mask = np.array([[0, 1, 0], [1, 0, 1]], dtype=np.uint8)
        self.assertEqual(encode(mask == 1), "2 2 6 1")
        self.assertEqual(encode(mask == 2), " ")
        self.assertEqual(encode(mask < 4), "1 6")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            Image.fromarray(mask).save(folder / "0023_a.png")
            template, output = folder / "sample.csv", folder / "submission.csv"
            with template.open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(COLUMNS)
                writer.writerows((f"0023_a_{i}", i, "0" * 140000) for i in [1, 3, 0, 2])
            self.assertEqual(export(folder, output, template), 4)
            with output.open(newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([r["id"] for r in rows], ["0023_a_1", "0023_a_3", "0023_a_0", "0023_a_2"])
            self.assertEqual(rows[0]["predicted"], "2 2 6 1")
            self.assertEqual(rows[1]["predicted"], " ")
            with template.open("a", newline="") as file:
                csv.writer(file).writerow(("0023_a_0", 0, ""))
            with self.assertRaises(ValueError):
                export(folder, output, template)

    def test_manifest_prevents_split_and_id_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pairs.csv"

            def write(val_id, val_image):
                with path.open("w", encoding="utf-8", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(FIELDS)
                    writer.writerow(("a/1", "train", "train/part-000/images/a/1.png",
                                     "train/part-000/masks/a/1.png"))
                    writer.writerow((val_id, "val", val_image, f"val/part-000/masks/{val_id}.png"))

            write("a/1", "val/part-000/images/a/1.png")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_pairs(path)
            write("a/2", "train/part-000/images/a/2.png")
            with self.assertRaisesRegex(ValueError, "unexpected"):
                read_pairs(path)

    def test_water_crop_contains_selected_pixel_at_image_edges(self):
        for y, x in [(0, 0), (12, 19), (5, 10)]:
            mask = np.full((13, 20), 255, dtype=np.uint8)
            mask[y, x] = 2
            for _ in range(8):
                left, top = crop_origin(mask, 7, 1.0)
                self.assertTrue(np.any(mask[top:top+7, left:left+7] == 2))
        mask.fill(0)
        left, top = crop_origin(mask, 7, 1.0)
        self.assertEqual(mask[top:top+7, left:left+7].shape, (7, 7))

    def test_void_and_global_scores(self):
        target = torch.tensor([[[0, 0, 0], [1, 0, 255]]])
        pred = torch.tensor([[[0, 0, 1], [1, 0, 3]]])
        result = scores(confusion(pred, target))
        self.assertAlmostEqual(result["macro_dice"], (6/7 + 2/3) / 2)
        self.assertIsNone(result["iou_trees"])
        logits = torch.randn(1, 4, 2, 3)
        edge_logits = torch.randn(1, 2, 3)
        before = objective(logits, edge_logits, target)
        logits[0, :, 1, 2] = torch.tensor([10., 20., -30., -40.])
        edge_logits[0, 1, 2] = 50.
        torch.testing.assert_close(before, objective(logits, edge_logits, target))
        edge, safe = boundaries(torch.tensor([[[0, 255, 0], [0, 0, 0]]]))
        self.assertFalse(edge.any())
        self.assertFalse(safe[0, 0, 1])
        self.assertEqual(objective(logits, edge_logits, torch.full_like(target, 255)).item(), 0)

    def test_sliding_window_preserves_coordinates(self):
        class PixelModel(nn.Module):
            def forward(self, x):
                return torch.cat((x, torch.zeros_like(x[:, :1])), dim=1), None
        pixels = np.random.default_rng(5).integers(0, 256, (13, 53, 3), dtype=np.uint8)
        raw = pixels.astype(np.float32) / 127.5 - 1
        expected = np.concatenate((raw, np.zeros_like(raw[:, :, :1])), axis=2).argmax(2)
        actual = predict_image(PixelModel(), Image.fromarray(pixels), torch.device("cpu"), 24, 8, 2)
        np.testing.assert_array_equal(actual, expected)

    def test_mask_and_rgb_impulse_use_the_same_directional_kernels(self):
        mask = np.zeros((11, 11), dtype=np.uint8)
        mask[5, 5] = 1
        labels = torch.nn.functional.one_hot(torch.from_numpy(mask).long(), 2)
        labels = labels.permute(2, 0, 1)[None].float()
        bank = torch.tensor(KERNELS, dtype=torch.float32)
        rgb = Image.fromarray(mask * 255).convert("RGB")
        for index, rgb_filter in enumerate(RGB_FILTERS, start=1):
            spread = blur_targets(labels, torch.tensor([index]), bank)
            rgb_blurred = np.asarray(rgb.filter(rgb_filter))[:, :, 0] / 255
            np.testing.assert_allclose(rgb_blurred, spread[0, 1], atol=1 / 255)
        torch.testing.assert_close(blur_targets(labels, torch.tensor([0]), bank), labels)

    def test_soft_targets_and_final_boundaries_ignore_void(self):
        target = torch.zeros((1, 9, 9), dtype=torch.long)
        target[:, :, 5:] = 1
        target[:, 4, 4] = 255
        labels = torch.nn.functional.one_hot(target.masked_fill(target == 255, 0), 4)
        labels = labels.permute(0, 3, 1, 2) * (target != 255).unsqueeze(1)
        bank = torch.tensor(KERNELS, dtype=torch.float32)
        spread = blur_targets(labels.float(), torch.tensor([2]), bank)
        self.assertAlmostEqual(spread[0, :, 4, 5].sum().item(), 1.0)
        self.assertGreater(spread[0, 0, 4, 5].item(), 0.0)
        self.assertEqual(spread[0, 2, 4, 5].item(), 0.0)
        logits = labels.float() * 5
        valid = target != 255
        correct = semantic_boundary_loss(logits, target, valid)
        reversed_scores = semantic_boundary_loss(-logits, target, valid)
        self.assertLess(correct.item(), reversed_scores.item())
        changed = logits.clone()
        changed[0, :, 4, 4] = 100.0
        torch.testing.assert_close(correct, semantic_boundary_loss(changed, target, valid))
        torch.testing.assert_close(
            objective(logits, None, target, blur_target_mix=0.35, kernel_ids=torch.tensor([2]), blur_bank=bank),
            objective(changed, None, target, blur_target_mix=0.35, kernel_ids=torch.tensor([2]), blur_bank=bank),
        )


class ResumeContract(unittest.TestCase):
    def test_recover_after_last_checkpoint_before_best(self):
        # Two short epochs exercise the same optimizer and checkpoint path as a server run.
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (root / "pairs.csv").open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=FIELDS)
                writer.writeheader()
                for i, split in enumerate(["train", "train", "train", "train", "val", "val"]):
                    tile_id = f"fixture/{i:04}"
                    names = [f"{split}/part-000/{role}/{tile_id}.png" for role in ("images", "masks")]
                    rng = np.random.default_rng(i)
                    for name, shape, high in zip(names, [(32, 32, 3), (32, 32)], [256, 4]):
                        path = root / name
                        path.parent.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(rng.integers(high, size=shape, dtype=np.uint8)).save(path)
                    writer.writerow(dict(zip(FIELDS, (tile_id, split, *names))))
            self.assertEqual(len(read_pairs(root / "pairs.csv")), 6)
            cfg = dict(experiment="full", epochs=2, seed=42, width=8, crop=32, batch_size=2,
                       lr=0.0005, weight_decay=0.0001, workers=0, amp=False, limit_train=0, limit_val=0)
            clean, retry = root / "clean", root / "retry"
            clean.mkdir()
            retry.mkdir()
            fit(cfg, root, clean, torch.device("cpu"), False)
            from groundcover.runtime import save_checkpoint

            def interrupt(path, state):
                if path.name == "best.pt":
                    raise InterruptedError("simulated interruption")
                save_checkpoint(path, state)

            with patch("groundcover.train.save_checkpoint", side_effect=interrupt):
                with self.assertRaises(InterruptedError):
                    fit(cfg, root, retry, torch.device("cpu"), False)
            fit(cfg, root, retry, torch.device("cpu"), True)
            for name in ("best.pt", "last.pt"):
                original = torch.load(clean / name, weights_only=True)
                recovered = torch.load(retry / name, weights_only=True)
                self.assertEqual(original["epoch"], recovered["epoch"])
                self.assertEqual(original["best_score"], recovered["best_score"])
                for key, value in original["model"].items():
                    torch.testing.assert_close(value, recovered["model"][key], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
