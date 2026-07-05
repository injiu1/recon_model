import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from recon_task.recon_minimal.recon_model import build_model


def calc_psnr_torch(pred: torch.Tensor, target: torch.Tensor, data_range: float = 2.0) -> float:
    mse = torch.mean((pred - target) ** 2).item()
    if mse <= 1e-12:
        return 999.9
    psnr = 10.0 * np.log10((data_range * data_range) / mse)
    return float(psnr)


def load_qp_from_meta(meta_path: Path) -> int:
    with open(meta_path, "r", encoding="utf-8") as fp:
        meta = json.load(fp)
    return int(meta.get("qp", 0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate recon-only model with a captured sample.")
    parser.add_argument(
        "--weight_path",
        type=str,
        default="recon_task/recon_minimal/recon_weight.pth",
        help="Path to recon-only weight file.",
    )
    parser.add_argument(
        "--codeword_path",
        type=str,
        required=True,
        help="Path to codeword_soft.npy captured from the I-frame decode pipeline.",
    )
    parser.add_argument(
        "--xhat_ref_path",
        type=str,
        required=True,
        help="Path to reference x_hat.npy captured from the I-frame decode pipeline.",
    )
    parser.add_argument(
        "--meta_path",
        type=str,
        default=None,
        help="Optional meta.json path. If provided, qp will be read from metadata.",
    )
    parser.add_argument(
        "--qp",
        type=int,
        default=0,
        help="QP index used to select q_recon. Ignored if --meta_path is provided and contains qp.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device for validation, e.g. cpu or cuda:0",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    payload = torch.load(args.weight_path, map_location="cpu")

    model = build_model().to(device)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()

    qp = args.qp
    if args.meta_path is not None:
        qp = load_qp_from_meta(Path(args.meta_path))

    codeword_soft = torch.from_numpy(np.load(args.codeword_path)).float().to(device)
    xhat_ref = torch.from_numpy(np.load(args.xhat_ref_path)).float().to(device)

    with torch.no_grad():
        xhat_pred = model(codeword_soft, qp=qp)

    abs_err = torch.abs(xhat_pred - xhat_ref)
    max_abs_err = float(abs_err.max().item())
    mean_abs_err = float(abs_err.mean().item())
    psnr = calc_psnr_torch(xhat_pred, xhat_ref, data_range=2.0)

    print(f"weight_path   : {args.weight_path}")
    print(f"codeword_path : {args.codeword_path}")
    print(f"xhat_ref_path : {args.xhat_ref_path}")
    print(f"device        : {device}")
    print(f"qp            : {qp}")
    print(f"input_shape   : {tuple(codeword_soft.shape)}")
    print(f"output_shape  : {tuple(xhat_pred.shape)}")
    print(f"max_abs_err   : {max_abs_err:.10f}")
    print(f"mean_abs_err  : {mean_abs_err:.10f}")
    print(f"psnr          : {psnr:.6f} dB")


if __name__ == "__main__":
    main()
